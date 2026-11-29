#!/usr/bin/env python3
"""Paper 2: pairwise LLM judge on the native Kazakh prompt set (Hypotheses P6; P2-J1).

The judge is from a different model family than the teacher (Decision Log 2026-11-29 "Paper 2 teacher and
judge"). For every item it sees the user prompt and two answers in a random order (seeded per item and pair
index, so reruns give the same order), writes a short reason and ends with "Verdict: A", "Verdict: B" or
"Verdict: tie". Decoding is greedy.

Subcommands
  compare  System B against system A on predictions/native.jsonl. --a and --b take run ids (comma-separated;
           runs are paired by position, e.g. seed 1 with seed 1). Score per judgment: 1 if B wins, 0.5 for a
           tie, 0 if A wins. An unparsable verdict counts as a tie and is reported. Win rate of B = mean over
           items and run pairs; 95% CI by bootstrap over items (the same resampled items for every run pair).
           Writes results/judge/<name>.json (scores and verdict counts) and the judgments under
           results/judge/<name>.judgments.jsonl (git-ignored with results/).
  pairs    Judge a validation file {"id", "prompt", "answer_a", "answer_b"} (the 60 pairs you rate).
  agree    Judge agreement with your ratings: share of your non-tie pairs where the judge picks the same answer
           (a judge tie counts as disagreement); P6 needs >= 0.65. Cohen's kappa over the three labels is
           descriptive.
Usage:
  python -I scripts/eval/judge.py compare JUDGE --a p2-0.6b-T-s1,... --b p2-0.6b-N-s1,... --name 0.6b_N_vs_T
  python -I scripts/eval/judge.py pairs JUDGE data/p2/rating/pairs.jsonl OUT.jsonl
  python -I scripts/eval/judge.py agree HUMAN.jsonl JUDGED.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, package_versions, read_jsonl, sha256_file, user_turn, write_json, write_jsonl  # noqa: E402

JUDGE_VERSION = 'p2-judge-v1'
ORDER_SEED = 20261129
N_BOOT = 1000
BOOT_SEED = 20261031  # = metrics.BOOT_SEED
MAX_ANSWER_CHARS = 4000
JUDGE_PROMPT = """You are an expert evaluator of Kazakh-language assistants. A user wrote the request below in Kazakh. \
Compare the two answers.

Judge, in this order of importance:
1. Does the answer address the request correctly and completely, without invented facts?
2. Is it written in Kazakh (Cyrillic script), with correct grammar, natural wording and no mixing in of Russian \
or English?
3. Is it clear and well organized? Length alone is not a merit.

Ignore the order in which the answers appear. If both are equally good or equally bad, the verdict is a tie.

[Request]
{prompt}

[Answer A]
{first}

[Answer B]
{second}

Give your reason in at most three sentences, then end with exactly one line: "Verdict: A", "Verdict: B" or \
"Verdict: tie"."""
_VERDICT = re.compile(r'verdict\s*[:：]\s*\**\s*(A|B|tie)\b', re.I)


def b_first(item_id: str, pair: int, seed: int = ORDER_SEED) -> bool:
    """Whether system B's answer is shown first, fixed per (item, run pair)."""
    h = hashlib.sha256(f'{seed}:{pair}:{item_id}'.encode()).hexdigest()
    return random.Random(int(h[:16], 16)).random() < 0.5


def messages(prompt: str, first: str, second: str) -> list[dict]:
    clip = lambda t: (t or '').strip()[:MAX_ANSWER_CHARS] or '(empty)'  # noqa: E731
    return [{'role': 'user', 'content': JUDGE_PROMPT.format(prompt=prompt.strip(), first=clip(first),
                                                            second=clip(second))}]


def parse_verdict(text: str) -> str | None:
    """'first', 'second', 'tie' or None, from the last verdict line."""
    text = re.sub(r'<think>.*?</think>', '', text or '', flags=re.S)
    found = _VERDICT.findall(text)
    if not found:
        return None
    v = found[-1].lower()
    return {'a': 'first', 'b': 'second', 'tie': 'tie'}[v]


def score_b(verdict: str | None, b_is_first: bool) -> float:
    """1 if system B wins, 0.5 for a tie or no verdict, 0 if system A wins."""
    if verdict in (None, 'tie'):
        return 0.5
    return 1.0 if (verdict == 'first') == b_is_first else 0.0


def win_rate(w: np.ndarray, n: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """w: run pairs x items matrix of scores. Bootstrap over items, the same items for every run pair."""
    w = np.atleast_2d(np.asarray(w, dtype=float))
    rng = np.random.default_rng(seed)
    boots = np.array([w[:, rng.integers(0, w.shape[1], w.shape[1])].mean() for _ in range(n)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {'win_rate': float(w.mean()), 'ci_low': float(lo), 'ci_high': float(hi),
            'per_pair': [float(x) for x in w.mean(axis=1)], 'items': int(w.shape[1]),
            'run_pairs': int(w.shape[0]), 'n_boot': n, 'seed': seed}


def agreement(human: dict[str, str], judge: dict[str, str]) -> dict:
    """Labels 'a', 'b', 'tie' per pair id. Agreement on the human non-tie pairs; kappa over all shared pairs."""
    ids = sorted(set(human) & set(judge))
    decided = [i for i in ids if human[i] != 'tie']
    agree = sum(judge[i] == human[i] for i in decided)
    labels = ('a', 'b', 'tie')
    n = len(ids)
    po = sum(human[i] == judge[i] for i in ids) / n if n else float('nan')
    ph, pj = Counter(human[i] for i in ids), Counter(judge[i] for i in ids)
    pe = sum(ph[k] * pj[k] for k in labels) / n ** 2 if n else float('nan')
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else float('nan')
    return {'pairs': n, 'human_non_tie': len(decided), 'agree': agree,
            'agreement': agree / len(decided) if decided else float('nan'), 'threshold': 0.65,
            'passes': bool(decided) and agree / len(decided) >= 0.65, 'cohen_kappa': kappa,
            'human_labels': dict(ph), 'judge_labels': dict(pj)}


def load_llm(a):
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.judge, revision=a.revision, quantization=a.quantization, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, seed=ORDER_SEED)
    return llm, SamplingParams(temperature=0.0, max_tokens=512)


def run_judge(llm, sp, kw: dict, convs: list[list[dict]]) -> list[str]:
    return [o.outputs[0].text for o in llm.chat(convs, sp, chat_template_kwargs=kw)]


def cmd_compare(a) -> None:
    prompts = {r['id']: user_turn(r) for r in read_jsonl(Path(a.prompts))}
    runs_a, runs_b = a.a.split(','), a.b.split(',')
    if len(runs_a) != len(runs_b):
        raise SystemExit('--a and --b need the same number of runs (paired by position)')
    preds = {}
    for rid in runs_a + runs_b:
        path = a.results / rid / 'predictions' / 'native.jsonl'
        preds[rid] = {r['id']: r['hyp'] for r in read_jsonl(path)}
    ids = sorted(prompts)
    for rid, p in preds.items():
        if set(p) != set(ids):
            raise SystemExit(f'{rid}: predictions do not cover the native prompt set')
    jobs = []
    for k, (ra, rb) in enumerate(zip(runs_a, runs_b)):
        for i in ids:
            bf = b_first(i, k)
            first, second = (preds[rb][i], preds[ra][i]) if bf else (preds[ra][i], preds[rb][i])
            jobs.append({'pair': k, 'id': i, 'run_a': ra, 'run_b': rb, 'b_first': bf,
                         'conv': messages(prompts[i], first, second)})
    llm, sp = load_llm(a)
    outs = run_judge(llm, sp, json.loads(a.chat_kwargs), [j['conv'] for j in jobs])
    w = np.zeros((len(runs_a), len(ids)))
    col = {i: n for n, i in enumerate(ids)}
    verdicts = Counter()
    rows = []
    for j, text in zip(jobs, outs):
        v = parse_verdict(text)
        s = score_b(v, j['b_first'])
        w[j['pair'], col[j['id']]] = s
        verdicts['unparsed' if v is None else {1.0: 'b', 0.0: 'a', 0.5: 'tie'}[s]] += 1
        rows.append({k: j[k] for k in ('pair', 'id', 'run_a', 'run_b', 'b_first')} | {'verdict': v, 'score_b': s,
                                                                                      'judge_text': text})
    out = a.results / 'judge' / f'{a.name}.json'
    write_jsonl(out.with_suffix('.judgments.jsonl'), rows)
    first_wins = sum((r['verdict'] == 'first') for r in rows) / len(rows)
    write_json(out, {'name': a.name, 'judge': a.judge, 'revision': a.revision, 'quantization': a.quantization,
                     'chat_kwargs': json.loads(a.chat_kwargs), 'judge_version': JUDGE_VERSION,
                     'judge_prompt_sha256': hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest(),
                     'prompts_sha256': sha256_file(Path(a.prompts)), 'runs_a': runs_a, 'runs_b': runs_b,
                     'verdicts': dict(verdicts), 'first_position_win_share': first_wins,
                     **win_rate(w), 'packages': {**package_versions(), 'vllm': __import__('vllm').__version__}})
    print(json.dumps({'win_rate_b': float(w.mean()), 'verdicts': dict(verdicts)}))


def cmd_pairs(a) -> None:
    items = read_jsonl(Path(a.pairs))
    llm, sp = load_llm(a)
    outs = run_judge(llm, sp, json.loads(a.chat_kwargs),
                     [messages(r['prompt'], r['answer_a'], r['answer_b']) for r in items])
    label = {'first': 'a', 'second': 'b', 'tie': 'tie', None: 'tie'}
    write_jsonl(Path(a.out), [{'id': r['id'], 'label': label[parse_verdict(t)], 'parsed': parse_verdict(t) is not None,
                               'judge_text': t} for r, t in zip(items, outs)])


def cmd_agree(a) -> None:
    human = {r['id']: r['label'] for r in read_jsonl(Path(a.human))}
    judge = {r['id']: r['label'] for r in read_jsonl(Path(a.judged))}
    print(json.dumps(agreement(human, judge), indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('compare', 'pairs'):
        p = sub.add_parser(name)
        p.add_argument('judge')
        p.add_argument('--revision')
        p.add_argument('--quantization')
        p.add_argument('--max-model-len', type=int, default=8192)
        p.add_argument('--gpu-mem', type=float, default=0.92)
        p.add_argument('--chat-kwargs', default='{}')
        if name == 'compare':
            p.add_argument('--a', required=True)
            p.add_argument('--b', required=True)
            p.add_argument('--name', required=True)
            p.add_argument('--prompts', default=str(Path(__file__).resolve().parents[2] / 'data' / 'eval'
                                                    / 'native_prompts.jsonl'))
            p.add_argument('--results', type=Path, default=RESULTS)
        else:
            p.add_argument('pairs')
            p.add_argument('out')
    p = sub.add_parser('agree')
    p.add_argument('human')
    p.add_argument('judged')
    a = ap.parse_args()
    {'compare': cmd_compare, 'pairs': cmd_pairs, 'agree': cmd_agree}[a.cmd](a)


if __name__ == '__main__':
    main()

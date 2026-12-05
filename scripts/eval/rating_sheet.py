#!/usr/bin/env python3
"""Paper 2 rating sheet (vault: 4 Experiments/P2-J1): the 120 items you rate, drawn with a fixed seed.

- 60 training rows from the judge-graded generated pool (data/p2/pools/gen_filtered.jsonl), 15 for each judge
  score 5, 4, 3 and 2 (no row scored 1), spread over the four tasks. You rate each 1-3 without seeing its score.
- 60 answer pairs on the native prompt set: cell N against cell T (the P6 comparison), 30 at 0.6B and 30 at
  1.7B, seed run k = 1, 2, 3 in turn; answer order drawn per item. Pairs whose answers are identical are skipped.
Writes data/p2/rating/: train_items.jsonl and pairs.jsonl (what you see), train_key.jsonl and pairs_key.jsonl
(judge scores, which answer is N; never shown on the sheet), manifest.json (counts, seeds, sha256).
pairs.jsonl is the input of `judge.py pairs`, so the judge rates exactly the pairs you rate.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from common import RESULTS, read_jsonl, sha256_file, write_jsonl  # noqa: E402

SEED = 20261205
PER_SCORE = 15
SCORES = (5, 4, 3, 2)
TASKS = ('qa', 'explain', 'summary', 'rewrite')
PAIRS_PER_SIZE = 30
SIZES = ('0.6b', '1.7b')
POOL = ROOT / 'data' / 'p2' / 'pools'
OUT = ROOT / 'data' / 'p2' / 'rating'


def run(size: str, cell: str, seed: int) -> str:
    return f'p1-{size}-lora-r16-lr2e-3-s{seed}' if cell == 'T' else f'p2-{size}-n-lora-r16-lr2e-3-s{seed}'


def pick_train(rows: list[dict], scores: dict[str, int], rng: random.Random) -> list[dict]:
    """PER_SCORE rows per judge score, taking tasks in turn so each score covers all four tasks."""
    by = defaultdict(list)
    for r in rows:
        s = scores.get(r['id'])
        if s in SCORES:
            by[(s, r['task'])].append(r)
    picked = []
    for s in SCORES:
        pools = {t: rng.sample(by[(s, t)], len(by[(s, t)])) for t in TASKS}
        got, i = [], 0
        while len(got) < PER_SCORE and any(pools.values()):
            t = TASKS[i % len(TASKS)]
            if pools[t]:
                got.append(pools[t].pop())
            i += 1
        if len(got) < PER_SCORE:
            raise ValueError(f'score {s}: only {len(got)} rows')
        picked += got
    rng.shuffle(picked)
    return picked


def pick_pairs(prompts: list[dict], rng: random.Random, results: Path = RESULTS) -> list[tuple]:
    preds = {}

    def load(rid):
        if rid not in preds:
            preds[rid] = {r['id']: r for r in read_jsonl(results / rid / 'predictions' / 'native.jsonl')}
        return preds[rid]
    out = []
    for size in SIZES:
        order = rng.sample(prompts, len(prompts))
        n = 0
        for p in order:
            if n == PAIRS_PER_SIZE:
                break
            seed = n % 3 + 1
            t, nn = load(run(size, 'T', seed))[p['id']], load(run(size, 'N', seed))[p['id']]
            if t['hyp'].strip() == nn['hyp'].strip():
                continue
            n_first = rng.random() < 0.5
            out.append((p, size, seed, t, nn, n_first))
            n += 1
    rng.shuffle(out)
    return out


def main() -> None:
    rng = random.Random(SEED)
    scores = {r['id']: r['judge_score'] for r in read_jsonl(POOL / 'gen_graded.scores.jsonl')}
    rows = read_jsonl(POOL / 'gen_filtered.jsonl')
    passages = {}
    for f in sorted((ROOT / 'data' / 'raw' / 'native').glob('*.jsonl')):
        passages.update({p['id']: p for p in read_jsonl(f)})
    train = pick_train(rows, scores, rng)
    missing = [r['id'] for r in train if r.get('passage_id') not in passages]
    if missing:
        raise SystemExit(f'passage missing for {len(missing)} rows, e.g. {missing[0]}')
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / 'train_items.jsonl', [
        {'id': f't{i + 1:02d}', 'task': r['task'], 'instruction': r['instruction'], 'input': r.get('input', ''),
         'output': r['output'], 'passage': passages[r['passage_id']]['text'],
         'passage_url': passages[r['passage_id']].get('url', '')} for i, r in enumerate(train)])
    write_jsonl(OUT / 'train_key.jsonl', [{'id': f't{i + 1:02d}', 'row_id': r['id'], 'judge_score': scores[r['id']]}
                                          for i, r in enumerate(train)])
    prompts = read_jsonl(ROOT / 'data' / 'eval' / 'native_prompts.jsonl')
    pairs = pick_pairs(prompts, rng)
    write_jsonl(OUT / 'pairs.jsonl', [
        {'id': f'p{i + 1:02d}', 'prompt': p['instruction'],
         'answer_a': (nn if nf else t)['hyp'], 'answer_b': (t if nf else nn)['hyp']}
        for i, (p, size, seed, t, nn, nf) in enumerate(pairs)])
    write_jsonl(OUT / 'pairs_key.jsonl', [
        {'id': f'p{i + 1:02d}', 'prompt_id': p['id'], 'size': size, 'seed': seed, 'n_is': 'a' if nf else 'b',
         'run_n': run(size, 'N', seed), 'run_t': run(size, 'T', seed),
         'finished_n': nn['finished'], 'finished_t': t['finished']}
        for i, (p, size, seed, t, nn, nf) in enumerate(pairs)])
    manifest = {'seed': SEED, 'train_items': len(train), 'per_score': PER_SCORE, 'pairs': len(pairs),
                'pairs_per_size': PAIRS_PER_SIZE,
                'sha256': {f.name: sha256_file(f) for f in sorted(OUT.glob('*.jsonl'))}}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()

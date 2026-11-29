#!/usr/bin/env python3
"""Paper 2: build a training cell at a matched token budget (P6-P8 pre-registration).

Draws rows (seeded shuffle, no repeats) from a Kazakh pool and, for replay cells, a Russian/English pool,
until each part reaches its share of the budget. Tokens are counted exactly as train_sft.py counts them
(non-padding tokens of chat prompt + answer + <|im_end|>, Qwen3 tokenizer of the 0.6B pin; 0.6B and 1.7B
share the tokenizer). The cell is accepted only if its total is within TOLERANCE of the budget.

Writes data/p2/<name>/train.jsonl and data/p2/<name>/manifest.json.
Usage: python -I scripts/datagen/mix.py NAME --kk POOL.jsonl [--replay POOL.jsonl --replay-share 0.2]
       [--parallel POOL.jsonl --parallel-cap 0.2] [--kk-as-is]
Rows longer than the training max_length (configs/p2_lora.yaml) are dropped from every pool, except a
--kk-as-is pool (the Paper 1 split), whose long rows count as max_length tokens (train_sft.py truncates them).
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402

BUDGET = 4_557_722  # non-padding tokens of the Paper 1 split (run records p1-*-lora-r16-lr2e-3-s1)
TOLERANCE = 0.02
MIX_SEED = 20261129


def take(pool: list[dict], target: int, count, rng: random.Random) -> tuple[list[dict], int]:
    """Shuffle once, then add rows while the running total stays at or below target (skip rows that overshoot)."""
    order = pool[:]
    rng.shuffle(order)
    out, total = [], 0
    for row in order:
        n = count(row)
        if total + n > target:
            continue
        out.append(row)
        total += n
        if total >= target:
            break
    return out, total


def fit(pool: list[dict] | None, count, max_length: int | None) -> tuple[list[dict], int]:
    """Drop rows longer than max_length tokens: train_sft.py would cut them mid-answer (no <|im_end|>)."""
    if not pool or max_length is None:
        return pool or [], 0
    kept = [r for r in pool if count(r) <= max_length]
    return kept, len(pool) - len(kept)


def build(kk_pool, replay_pool, replay_share: float, count, budget: int = BUDGET, seed: int = MIX_SEED,
          parallel_pool=None, parallel_cap: float = 0.0, max_length: int | None = None, kk_as_is: bool = False):
    """Replay rows are drawn first (rng from seed), so T+R and N+R get the same replay rows; parallel rows
    (N cells) are drawn with their own rng (seed + 1) up to parallel_cap x budget, so N and N+R get the same
    parallel rows; the Kazakh pool fills the rest.

    With max_length (the training max_length), rows longer than it are dropped from every pool before drawing,
    except the Kazakh pool when kk_as_is (the Paper 1 translated split, used as in Paper 1); there a long row
    counts as max_length tokens, as train_sft.py counts it after truncation."""
    replay_pool, d_replay = fit(replay_pool, count, max_length)
    parallel_pool, d_par = fit(parallel_pool, count, max_length)
    kk_pool, d_kk = (kk_pool, 0) if kk_as_is else fit(kk_pool, count, max_length)
    if max_length is not None:
        full = count
        count = lambda r: min(full(r), max_length)  # noqa: E731
    rng = random.Random(seed)
    replay_target = round(budget * replay_share)
    replay, rt = take(replay_pool, replay_target, count, rng) if replay_share else ([], 0)
    par, pt = (take(parallel_pool, round(budget * parallel_cap), count, random.Random(seed + 1))
               if parallel_pool and parallel_cap else ([], 0))
    kk, kt = take(kk_pool, budget - rt - pt, count, rng)
    rows = kk + par + replay
    rng.shuffle(rows)
    total = kt + pt + rt
    if abs(total - budget) > TOLERANCE * budget:
        raise ValueError(f'cell has {total} tokens, budget {budget} ± {TOLERANCE:.0%}: pool too small')
    return rows, {'tokens_total': total, 'tokens_kk_pool': kt, 'tokens_parallel': pt, 'tokens_replay': rt,
                  'replay_share_actual': rt / total if total else 0.0,
                  'parallel_share_actual': pt / total if total else 0.0,
                  'max_length': max_length, 'kk_as_is': kk_as_is,
                  'dropped_too_long': {'kk': d_kk, 'parallel': d_par if parallel_cap else 0,
                                       'replay': d_replay if replay_share else 0}}


def max_length(config: str = 'p2_lora.yaml') -> int:
    """The training max_length of the Paper 2 cells (train_sft.py --config configs/p2_lora.yaml)."""
    import yaml
    return int(yaml.safe_load((Path(__file__).resolve().parents[2] / 'configs' / config)
                              .read_text(encoding='utf-8'))['max_length'])


def qwen_counter():
    from transformers import AutoTokenizer
    from common import chat_prompt, load_models, user_turn
    pin = load_models()['0.6b']
    tok = AutoTokenizer.from_pretrained(pin['model_id'], revision=pin['revision'])

    cache = {}  # by object id: pools stay in memory for the whole run, and fit() and take() both count

    def count(row: dict) -> int:
        if id(row) not in cache:
            prompt = tok(chat_prompt(tok, user_turn(row)), add_special_tokens=False)['input_ids']
            completion = tok(row['output'].strip() + tok.eos_token, add_special_tokens=False)['input_ids']
            cache[id(row)] = len(prompt) + len(completion)
        return cache[id(row)]
    return count, pin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--kk', type=Path, required=True, help='filtered Kazakh pool (generated, parallel or translated)')
    ap.add_argument('--replay', type=Path, help='filtered Russian/English pool')
    ap.add_argument('--replay-share', type=float, default=0.0)
    ap.add_argument('--parallel', type=Path, help='filtered translation-row pool (N cells)')
    ap.add_argument('--parallel-cap', type=float, default=0.2, help='max share of the budget for --parallel rows')
    ap.add_argument('--kk-as-is', action='store_true',
                    help='the --kk pool is the Paper 1 translated split: keep its long rows (truncated in training)')
    a = ap.parse_args()
    if a.replay_share and not a.replay:
        raise SystemExit('--replay-share needs --replay')
    count, pin = qwen_counter()
    rows, stats = build(read_jsonl(a.kk), read_jsonl(a.replay) if a.replay else [], a.replay_share, count,
                        parallel_pool=read_jsonl(a.parallel) if a.parallel else None,
                        parallel_cap=a.parallel_cap if a.parallel else 0.0,
                        max_length=max_length(), kk_as_is=a.kk_as_is)
    out = DATA / 'p2' / a.name
    write_jsonl(out / 'train.jsonl', rows)
    write_json(out / 'manifest.json', {
        'name': a.name, 'budget': BUDGET, 'tolerance': TOLERANCE, 'mix_seed': MIX_SEED,
        'replay_share_target': a.replay_share, **stats, 'rows': len(rows),
        'rows_by_lang': dict(Counter(r.get('lang', 'kk') for r in rows)),
        'rows_by_source': dict(Counter(r.get('source', '') for r in rows)),
        'rows_by_task': dict(Counter(r.get('task', '') for r in rows)),
        'kk_pool': {'path': str(a.kk), 'sha256': sha256_file(a.kk)},
        'replay_pool': {'path': str(a.replay), 'sha256': sha256_file(a.replay)} if a.replay else None,
        'parallel_pool': ({'path': str(a.parallel), 'sha256': sha256_file(a.parallel), 'cap': a.parallel_cap}
                          if a.parallel else None),
        'tokenizer': pin, 'train_sha256': sha256_file(out / 'train.jsonl')})
    print(stats)


if __name__ == '__main__':
    main()

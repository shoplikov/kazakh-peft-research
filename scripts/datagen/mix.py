#!/usr/bin/env python3
"""Paper 2: build a training cell at a matched token budget (P6-P8 pre-registration).

Draws rows (seeded shuffle, no repeats) from a Kazakh pool and, for replay cells, a Russian/English pool,
until each part reaches its share of the budget. Tokens are counted exactly as train_sft.py counts them
(non-padding tokens of chat prompt + answer + <|im_end|>, Qwen3 tokenizer of the 0.6B pin; 0.6B and 1.7B
share the tokenizer). The cell is accepted only if its total is within TOLERANCE of the budget.

Writes data/p2/<name>/train.jsonl and data/p2/<name>/manifest.json.
Usage: python -I scripts/datagen/mix.py NAME --kk POOL.jsonl [--replay POOL.jsonl --replay-share 0.2]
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


def build(kk_pool, replay_pool, replay_share: float, count, budget: int = BUDGET, seed: int = MIX_SEED):
    rng = random.Random(seed)
    replay_target = round(budget * replay_share)
    replay, rt = take(replay_pool, replay_target, count, rng) if replay_share else ([], 0)
    kk, kt = take(kk_pool, budget - rt, count, rng)
    rows = kk + replay
    rng.shuffle(rows)
    total = kt + rt
    if abs(total - budget) > TOLERANCE * budget:
        raise ValueError(f'cell has {total} tokens, budget {budget} ± {TOLERANCE:.0%}: pool too small')
    return rows, {'tokens_total': total, 'tokens_kk_pool': kt, 'tokens_replay': rt,
                  'replay_share_actual': rt / total if total else 0.0}


def qwen_counter():
    from transformers import AutoTokenizer
    from common import chat_prompt, load_models, user_turn
    pin = load_models()['0.6b']
    tok = AutoTokenizer.from_pretrained(pin['model_id'], revision=pin['revision'])

    def count(row: dict) -> int:
        prompt = tok(chat_prompt(tok, user_turn(row)), add_special_tokens=False)['input_ids']
        completion = tok(row['output'].strip() + tok.eos_token, add_special_tokens=False)['input_ids']
        return len(prompt) + len(completion)
    return count, pin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--kk', type=Path, required=True, help='filtered Kazakh pool (generated, parallel or translated)')
    ap.add_argument('--replay', type=Path, help='filtered Russian/English pool')
    ap.add_argument('--replay-share', type=float, default=0.0)
    a = ap.parse_args()
    if a.replay_share and not a.replay:
        raise SystemExit('--replay-share needs --replay')
    count, pin = qwen_counter()
    rows, stats = build(read_jsonl(a.kk), read_jsonl(a.replay) if a.replay else [], a.replay_share, count)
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
        'tokenizer': pin, 'train_sha256': sha256_file(out / 'train.jsonl')})
    print(stats)


if __name__ == '__main__':
    main()

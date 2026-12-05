#!/usr/bin/env python3
"""Paper 2 exploratory step-matched control: cell T_S (vault: Decision Log 2026-12-05 "Step-matched control").

At the matched token budget, cell N trains 182 optimizer steps and cell T 625, because native rows are longer.
T_S takes as many rows from the Paper 1 training file (cell T) as cell N has, drawn uniformly without
replacement with a fixed seed, so one epoch at effective batch 32 gives N's step count with T's data.
It holds about a third of the token budget: it matches steps, not tokens.
Writes data/p2/t_s/train.jsonl and manifest.json (counts and sha256 only).
With --full it copies the whole of cell T to data/p2/<out>/ for control T_B (all tokens, run at a larger
effective batch so the step count matches; configs/p2_lora_b110.yaml; Decision Log 2026-12-05).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from common import PROCESSED, read_jsonl, sha256_file, write_jsonl  # noqa: E402

SEED = 20261205


def subsample(rows: list, n: int, seed: int = SEED) -> list:
    if n > len(rows):
        raise ValueError(f'need {n} rows, pool has {len(rows)}')
    idx = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [rows[i] for i in idx]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--match', default='n', help='cell whose row count (and so step count) to match')
    ap.add_argument('--out', default='t_s')
    ap.add_argument('--full', action='store_true', help='copy all of cell T (control T_B)')
    a = ap.parse_args()
    pool_path = PROCESSED / 'train.jsonl'
    match_dir = ROOT / 'data' / 'p2' / a.match
    n = json.loads((match_dir / 'manifest.json').read_text())['rows']
    pool = list(read_jsonl(pool_path))
    rows = pool if a.full else subsample(pool, n)
    out = ROOT / 'data' / 'p2' / a.out
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / 'train.jsonl', rows)
    purpose = ('exploratory control T_B: all of cell T, trained at effective batch 110 for the steps of cell %s'
               if a.full else 'exploratory step-matched control (steps of cell %s, data of cell T)') % a.match
    manifest = {'name': a.out, 'purpose': purpose, 'full': a.full,
                'seed': SEED, 'rows': len(rows), 'matched_cell': a.match, 'matched_rows': n,
                'pool': {'path': 'data/processed/train.jsonl', 'sha256': sha256_file(pool_path)},
                'train_sha256': sha256_file(out / 'train.jsonl')}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()

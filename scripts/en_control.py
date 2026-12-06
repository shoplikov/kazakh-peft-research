#!/usr/bin/env python3
"""Paper 1 exploratory control E: LoRA trained on the English originals of the training examples
(vault: Decision Log 2026-12-06 "English-Alpaca control"). Scores and counts only; no text printed.

Cells per size (0.6b, 1.7b) and learning rate (2e-3, 5e-4), LoRA r = 16, seeds 1-3:
  U  p1-<size>-untuned
  T  p1-<size>-lora-r16-lr<rate>-s<seed>      (Kazakh translation of the examples; Paper 1 runs)
  E  p2-<size>-en-lora-r16-lr<rate>-s<seed>   (English originals of the same examples, same steps)
For every metric: cell means and seed SDs, and the contrasts E - U, T - U and E - T as differences of seed
means with a paired bootstrap 95% CI over items (the same resampled items for every run).
Writes results/summary/en_control.csv. Not pre-registered: nothing here enters a hypothesis verdict.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'eval'))
import compare_runs as C  # noqa: E402
import metrics as M  # noqa: E402
import p2_compare as P  # noqa: E402
from common import RESULTS  # noqa: E402

SIZES = ('0.6b', '1.7b')
RATES = ('2e-3', '5e-4')
SEEDS = (1, 2, 3)
CELLS = {'T': 'p1-{s}-lora-r16-lr{lr}-s{k}', 'E': 'p2-{s}-en-lora-r16-lr{lr}-s{k}'}
EXTRA = ('latin_kken',)


def cell_runs(recs: dict, size: str, cell: str, rate: str) -> list[str]:
    if cell == 'U':
        rid = f'p1-{size}-untuned'
        return [rid] if rid in recs else []
    ids = [CELLS[cell].format(s=size, lr=rate, k=k) for k in SEEDS]
    return [r for r in ids if r in recs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', type=Path, default=RESULTS)
    ap.add_argument('--n-boot', type=int, default=M.N_BOOT)
    ap.add_argument('--allow-partial', action='store_true', help='report cells with fewer than three seeds')
    args = ap.parse_args()
    recs = C.load_records(args.root, paper1_only=False)
    ref_path = args.root / 'reference' / 'apertium_flores_kk_refs.json'
    ref_rate = C.json.loads(ref_path.read_text())['rate'] if ref_path.exists() else None
    metrics = [m for m in C.METRICS if m != 'truncation_rate'] + list(EXTRA)
    cache: dict = {}

    def stats(rid, metric):
        if (rid, metric) not in cache:
            d = recs[rid]['_dir']
            cache[(rid, metric)] = P.extra_stats(d, metric) if metric in EXTRA else C.item_stats(d, metric, ref_rate)
        return cache[(rid, metric)]

    rows, missing = [], []
    for size in SIZES:
        for rate in RATES:
            runs = {c: cell_runs(recs, size, c, rate) for c in ('U', 'T', 'E')}
            short = [f'{c}: {len(runs[c])} of 3' for c in ('T', 'E') if len(runs[c]) != 3]
            if not runs['U'] or not runs['T'] or not runs['E'] or (short and not args.allow_partial):
                missing.append(f'{size} {rate}: ' + (', '.join(short) or 'no untuned record'))
                continue
            for metric in metrics:
                st = {c: [stats(r, metric) for r in rids] for c, rids in runs.items()}
                if any(s is None for v in st.values() for s in v):
                    continue
                if len({tuple(s[0]) for v in st.values() for s in v}) != 1:
                    raise RuntimeError(f'{size} {rate} {metric}: item ids differ')
                score = st['U'][0][2]
                row = {'size': size, 'lr': rate, 'metric': metric, 'seeds_T': len(runs['T']), 'seeds_E': len(runs['E'])}
                for c in ('U', 'T', 'E'):
                    vals = [s[2](s[1]) for s in st[c]]
                    row[f'{c}_mean'] = statistics.mean(vals)
                    if c != 'U':
                        row[f'{c}_sd'] = statistics.stdev(vals) if len(vals) > 1 else None
                groups = {c: [s[1] for s in v] for c, v in st.items()}
                for name, (a, b) in {'E-U': ('E', 'U'), 'T-U': ('T', 'U'), 'E-T': ('E', 'T')}.items():
                    point, lo, hi = P.bootstrap({a: groups[a], b: groups[b]}, score,
                                                lambda m, a=a, b=b: m[a] - m[b], args.n_boot)
                    row.update({name: point, f'{name}_lo': lo, f'{name}_hi': hi})
                rows.append(row)
    if rows:
        C.write_csv(args.root / 'summary' / 'en_control.csv', rows)
    print(f'rows={len(rows)} -> {args.root / "summary" / "en_control.csv"}')
    for m in missing:
        print('MISSING', m)


if __name__ == '__main__':
    main()

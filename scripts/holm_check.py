#!/usr/bin/env python3
"""Exploratory multiplicity check for Paper 1 (not pre-registered; review 2026-11-30, fix 8).

For the 160 pre-registered tests (16 configurations x 10 metrics with a threshold), compute a two-sided
paired-bootstrap p-value for the change versus untuned (seeds pooled, same resampled items for every seed and
the base, as in compare_runs.py), apply Holm's step-down correction across all 160 at alpha = 0.05, and count
how many claim-rule hits (CI excludes 0 and |change| >= threshold) remain significant.

The 16 configurations use the learning rate chosen by validation loss (rsLoRA 5e-4, every other variant 2e-3);
the learning-rate search runs and the exploratory LoRA 5e-4 batch are excluded.
p = min(1, 2 * (1 + #{resampled change on the far side of 0}) / (n + 1)).
Writes results/summary/holm.csv and prints the counts. Scores and IDs only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_runs as C  # noqa: E402

SEED = 20261031


def chosen_lr(method: str) -> float:
    return 5e-4 if method == 'rslora' else 2e-3


def test_one(job):
    base_dir, run_dirs, metric, ref_rate, n = job
    base = C.item_stats(Path(base_dir), metric, ref_rate)
    per = [C.item_stats(Path(d), metric, ref_rate) for d in run_dirs]
    score = per[0][2]
    a, bs = base[1], [p[1] for p in per]
    if any(p[0] != base[0] for p in per):
        raise RuntimeError(f'item ids differ for {metric}')
    rng = np.random.default_rng(SEED)

    def change(idx=None):
        return float(np.mean([score(x if idx is None else x[idx]) for x in bs])) - score(a if idx is None else a[idx])

    delta = change()
    boots = np.array([change(rng.integers(0, len(a), len(a))) for _ in range(n)])
    far = (boots <= 0).sum() if delta > 0 else (boots >= 0).sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {'delta': delta, 'ci_low': float(lo), 'ci_high': float(hi), 'p': min(1.0, 2 * (1 + far) / (n + 1))}


def holm(ps: list[float], alpha: float = 0.05) -> list[bool]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    reject = [False] * len(ps)
    for k, i in enumerate(order):
        if ps[i] > alpha / (len(ps) - k):
            break
        reject[i] = True
    return reject


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--n-boot', type=int, default=10000)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    recs = C.load_records(C.RESULTS)
    ref_rate = json.loads((C.RESULTS / 'reference' / 'apertium_flores_kk_refs.json').read_text())['rate']
    groups: dict = {}
    for rid, rec in recs.items():
        if rec['method'].startswith('untuned') or C.base_id(rec, recs) is None:
            continue
        if abs(float(rec['lr']) - chosen_lr(rec['method'])) > 1e-9:
            continue
        groups.setdefault((rec['model_key'], rec['method'], rec.get('rank')), []).append(rid)
    metrics = [m for m, spec in C.METRICS.items() if spec[3] is not None]
    jobs, keys = [], []
    for (size, method, rank), rids in sorted(groups.items(), key=lambda kv: str(kv[0])):
        bid = C.base_id(recs[rids[0]], recs)
        for metric in metrics:
            keys.append((size, method, rank, len(rids), metric, C.METRICS[metric][3]))
            jobs.append((str(recs[bid]['_dir']), [str(recs[r]['_dir']) for r in rids], metric, ref_rate, args.n_boot))
    print(f'configurations={len(groups)} tests={len(jobs)} resamples={args.n_boot}', flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(test_one, jobs))
    rej = holm([r['p'] for r in res])
    rows = []
    for (size, method, rank, seeds, metric, thr), r, h in zip(keys, res, rej):
        hit = (r['ci_low'] > 0 or r['ci_high'] < 0) and abs(r['delta']) >= thr
        rows.append({'model_key': size, 'method': method, 'rank': rank, 'seeds': seeds, 'metric': metric,
                     'threshold': thr, **r, 'claim_rule_met': hit, 'holm_reject': h})
    C.write_csv(C.RESULTS / 'summary' / 'holm.csv', rows)
    hits = [x for x in rows if x['claim_rule_met']]
    print(f'claim-rule hits={len(hits)}; of these Holm-significant={sum(x["holm_reject"] for x in hits)}; '
          f'Holm-significant overall={sum(rej)}')
    for x in hits:
        if not x['holm_reject']:
            print('  lost under Holm:', x['model_key'], x['method'], x['rank'], x['metric'],
                  f"delta={x['delta']:.2f} p={x['p']:.4f}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Paper 1 exploratory decoding check (vault: Decision Log 2026-12-06 "Decoding check").

The registered protocol decodes greedily. The Qwen3 model card suggests sampling for non-thinking mode
(temperature 0.7, top-p 0.8, top-k 20). This script asks whether the generation findings depend on that
choice: it recomputes the generation metrics from the predictions stored as '<task>@card.jsonl' (one
sampled output per item, fixed seed) and sets the change against the untuned model next to the greedy one.

Cells per size (0.6b, 1.7b): untuned, LoRA r = 16 at 2e-3 and at 5e-4 (seeds 1-3). Scores and counts only;
no text printed. Writes results/summary/decode_check.csv. Not pre-registered.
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
from common import RESULTS, read_jsonl  # noqa: E402

SIZES = ('0.6b', '1.7b')
RATES = ('2e-3', '5e-4')
SEEDS = (1, 2, 3)
DECODES = ('greedy', 'card')
# metric -> (prediction sets, kind)
METRICS = {
    'flores_en_kk_chrfpp': (['flores_en_kk'], 'chrf2'),
    'heldout_chrf': (['heldout'], 'chrf0'),
    'flores_kk_en_chrfpp': (['flores_kk_en'], 'chrf2'),
    'fidelity_kaz': (['heldout'], 'fidelity'),
    'apertium_relative': (['flores_en_kk', 'heldout'], 'apertium'),
    'loop_rate_kk': (['flores_en_kk', 'heldout'], 'loop'),
    'latin_kken': (['flores_kk_en'], 'latin'),
}


def stats(run_dir: Path, metric: str, decode: str, ref_rate: float | None):
    """(item ids, per-item statistics, score function), or None if a prediction file is missing."""
    files, kind = METRICS[metric]
    suffix = '' if decode == 'greedy' else f'@{decode}'
    rows = []
    for f in files:
        path = run_dir / 'predictions' / f'{f}{suffix}.jsonl'
        if not path.exists():
            return None
        rows += [dict(r, _set=f) for r in read_jsonl(path)]
    ids = [f"{r['_set']}:{r['id']}" for r in rows]
    np = P.np
    if kind in ('chrf2', 'chrf0'):
        wo = 2 if kind == 'chrf2' else 0
        st, _ = M.chrf_stats([r['hyp'] for r in rows], [r['ref'] for r in rows], wo)
        return ids, st, lambda x: M.chrf_from_stats(x, wo)
    if kind == 'fidelity':
        return ids, np.array([int(r['glotlid'] == 'kaz_Cyrl') for r in rows]), lambda x: 100 * M.mean_score(x)
    if kind == 'apertium':
        return ids, np.array([r['apertium'] for r in rows]), lambda x: 100 * M.ratio_score(x) / ref_rate
    if kind == 'loop':
        return ids, np.array([M.degenerate_loop(r['hyp'], r['finished']) for r in rows]), \
            lambda x: 100 * M.mean_score(x)
    if kind == 'latin':
        return ids, np.array([P.latin_major(r['hyp']) for r in rows]), lambda x: 100 * M.mean_score(x)
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', type=Path, default=RESULTS)
    ap.add_argument('--n-boot', type=int, default=M.N_BOOT)
    ap.add_argument('--allow-partial', action='store_true', help='report cells with fewer than three seeds')
    args = ap.parse_args()
    ref_rate = C.json.loads((args.root / 'reference' / 'apertium_flores_kk_refs.json').read_text())['rate']
    rows, missing = [], []
    for size in SIZES:
        u_dir = args.root / f'p1-{size}-untuned'
        for rate in RATES:
            t_dirs = [args.root / f'p1-{size}-lora-r16-lr{rate}-s{k}' for k in SEEDS]
            for metric in METRICS:
                row = {'size': size, 'lr': rate, 'metric': metric}
                for decode in DECODES:
                    u = stats(u_dir, metric, decode, ref_rate)
                    ts = [s for s in (stats(d, metric, decode, ref_rate) for d in t_dirs) if s is not None]
                    if u is None or not ts or (len(ts) != len(SEEDS) and not args.allow_partial):
                        missing.append(f'{size} {rate} {metric} {decode}: untuned {u is not None}, tuned {len(ts)} of 3')
                        continue
                    if len({tuple(s[0]) for s in [u] + ts}) != 1:
                        raise RuntimeError(f'{size} {rate} {metric} {decode}: item ids differ')
                    score = u[2]
                    vals = [score(s[1]) for s in ts]
                    point, lo, hi = P.bootstrap({'T': [s[1] for s in ts], 'U': [u[1]]}, score,
                                                lambda m: m['T'] - m['U'], args.n_boot)
                    row.update({f'{decode}_seeds': len(ts), f'{decode}_U': score(u[1]),
                                f'{decode}_T_mean': statistics.mean(vals),
                                f'{decode}_T_sd': statistics.stdev(vals) if len(vals) > 1 else None,
                                f'{decode}_T-U': point, f'{decode}_lo': lo, f'{decode}_hi': hi})
                if len(row) > 3:
                    rows.append(row)
    if rows:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        C.write_csv(args.root / 'summary' / 'decode_check.csv', [{c: r.get(c) for c in cols} for r in rows])
    print(f'rows={len(rows)} -> {args.root / "summary" / "decode_check.csv"}')
    for m in sorted(set(missing)):
        print('MISSING', m)


if __name__ == '__main__':
    main()

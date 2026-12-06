#!/usr/bin/env python3
"""Paper 2 data grid: cell means and pre-registered contrasts (scores and counts only; no text printed).

Cells per size (0.6b, 1.7b):
  T    p1-<size>-lora-r16-lr2e-3-s{1,2,3}  (Paper 1, reused)
  T5   p1-<size>-lora-r16-lr5e-4-s{1,2,3}  (comparator)
  U    p1-<size>-untuned
  T+R, N, N+R  p2-<size>-{t_r,n,n_r}-lora-r16-lr2e-3-s{1,2,3}
  T_S  p2-<size>-t_s-lora-r16-lr2e-3-s{1,2,3}  (exploratory step-matched control: T subsampled to N's rows and
       steps, Decision Log 2026-12-05; contrasts T_S - T and N - T_S, not part of any verdict)
  N-X, T+X, T_B  p2-<size>-{n_nx,t_x,t_b}-lora-r16-lr2e-3-s{1,2,3}  (exploratory attribution controls,
       Decision Log 2026-12-05 "Attribution controls": N without its translation rows, T plus them, all of T
       at N's step count; contrasts N - N-X, T+X - T, T_B - T and N - T_B, not part of any verdict)
  RS   p1-<size>-rslora-r16-lr5e-4-s{1,2,3}  (Paper 1 rsLoRA at its tuned rate; exploratory 'P8 margin' =
       (N+R - T) - (RS - T) with a joint item bootstrap, review 2026-12-05 Q8; the registered P8 test keeps
       its fixed thresholds)
Contrasts (Hypotheses P6-P8, pre-registered 2026-11-29): difference of seed means (cell - reference) with a
paired bootstrap 95% CI over items (the same resampled items for every run), and for P7 the recovery
(cell - T) / (U - T) with its CI. Writes results/summary/p2_cells.csv, p2_contrasts.csv and p2_verdicts.csv.
The judge part of P6 is not computed here (scripts/eval/judge.py).
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'eval'))
import compare_runs as C  # noqa: E402
import metrics as M  # noqa: E402
from common import RESULTS, read_jsonl  # noqa: E402

SIZES = ('0.6b', '1.7b')
CELLS = {'T': 'p1-{s}-lora-r16-lr2e-3-s{k}', 'T5': 'p1-{s}-lora-r16-lr5e-4-s{k}',
         'T+R': 'p2-{s}-t_r-lora-r16-lr2e-3-s{k}', 'N': 'p2-{s}-n-lora-r16-lr2e-3-s{k}',
         'N+R': 'p2-{s}-n_r-lora-r16-lr2e-3-s{k}', 'T_S': 'p2-{s}-t_s-lora-r16-lr2e-3-s{k}',
         'N-X': 'p2-{s}-n_nx-lora-r16-lr2e-3-s{k}', 'T+X': 'p2-{s}-t_x-lora-r16-lr2e-3-s{k}',
         'T_B': 'p2-{s}-t_b-lora-r16-lr2e-3-s{k}', 'RS': 'p1-{s}-rslora-r16-lr5e-4-s{k}'}
SEEDS = (1, 2, 3)
P8_METRICS = ('belebele_ru_acc', 'lcb_lpr')
P8_THRESH = {('0.6b', 'belebele_ru_acc'): 10.5, ('1.7b', 'belebele_ru_acc'): 11.9,
             ('0.6b', 'lcb_lpr'): 19.4, ('1.7b', 'lcb_lpr'): 38.8}


def latin_major(s: str) -> int:
    return int(len(re.findall(r'[A-Za-z]', s)) > len(re.findall(r'[Ѐ-ӿ]', s)))


def extra_stats(run_dir: Path, metric: str):
    """Metrics added for Paper 2: kk->en Latin-script share and native-set form metrics."""
    name = {'latin_kken': 'flores_kk_en'}.get(metric, 'native')
    path = run_dir / 'predictions' / f'{name}.jsonl'
    if not path.exists():
        return None
    rows = list(read_jsonl(path))
    ids = [f"{name}:{r['id']}" for r in rows]
    if metric == 'latin_kken':
        return ids, np.array([latin_major(r['hyp']) for r in rows]), lambda x: 100 * M.mean_score(x)
    if metric == 'native_fidelity':
        return ids, np.array([int(r['glotlid'] == 'kaz_Cyrl') for r in rows]), lambda x: 100 * M.mean_score(x)
    if metric == 'native_apertium_rate':
        return ids, np.array([r['apertium'] for r in rows]), lambda x: 100 * M.ratio_score(x)
    if metric == 'native_truncation':
        return ids, np.array([int(not r['finished']) for r in rows]), lambda x: 100 * M.mean_score(x)
    if metric == 'native_loop':
        return ids, np.array([M.degenerate_loop(r['hyp'], r['finished']) for r in rows]), \
            lambda x: 100 * M.mean_score(x)
    raise ValueError(metric)


EXTRA = ('latin_kken', 'native_fidelity', 'native_apertium_rate', 'native_truncation', 'native_loop')


def bootstrap(groups: dict[str, list], score, stat, n: int, seed: int = M.BOOT_SEED):
    """stat maps {group: mean score over its runs} to a number; items resampled jointly for all runs."""
    lens = {len(x) for g in groups.values() for x in g}
    if len(lens) != 1:
        raise ValueError('all runs need the same items')
    size = lens.pop()
    rng = np.random.default_rng(seed)

    def value(idx=None):
        return stat({g: float(np.mean([score(x if idx is None else x[idx]) for x in xs]))
                     for g, xs in groups.items()})
    point = value()
    boots = np.array([value(rng.integers(0, size, size)) for _ in range(n)])
    boots = boots[np.isfinite(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5]) if len(boots) else (float('nan'), float('nan'))
    return point, float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', type=Path, default=RESULTS)
    ap.add_argument('--n-boot', type=int, default=M.N_BOOT)
    args = ap.parse_args()
    recs = C.load_records(args.root, paper1_only=False)
    ref_path = args.root / 'reference' / 'apertium_flores_kk_refs.json'
    ref_rate = C.json.loads(ref_path.read_text())['rate'] if ref_path.exists() else None
    metrics = [m for m in C.METRICS if m != 'truncation_rate'] + list(EXTRA)
    cache: dict = {}

    def stats(rid, metric):
        if (rid, metric) not in cache:
            d = recs[rid]['_dir']
            cache[(rid, metric)] = extra_stats(d, metric) if metric in EXTRA else C.item_stats(d, metric, ref_rate)
        return cache[(rid, metric)]

    def runs(size, cell):
        if cell == 'U':
            rid = f'p1-{size}-untuned'
            return [rid] if rid in recs else []
        return [CELLS[cell].format(s=size, k=k) for k in SEEDS if CELLS[cell].format(s=size, k=k) in recs]

    cells_rows, contrasts, missing = [], [], []
    for size in SIZES:
        for cell in ('U', 'T', 'T5', 'T+R', 'N', 'N+R', 'T_S', 'N-X', 'T+X', 'T_B', 'RS'):
            rids = runs(size, cell)
            if cell != 'U' and len(rids) != 3:
                missing.append(f'{size} {cell}: {len(rids)} of 3 seeds')
            for metric in metrics:
                st = [stats(r, metric) for r in rids]
                if not st or any(s is None for s in st):
                    continue
                vals = [s[2](s[1]) for s in st]
                cells_rows.append({'size': size, 'cell': cell, 'metric': metric, 'seeds': len(vals),
                                   'mean': statistics.mean(vals),
                                   'sd': statistics.stdev(vals) if len(vals) > 1 else None})

        def contrast(name, metric, groups, stat, threshold=None, rule='diff'):
            st = {g: [stats(r, metric) for r in rids] for g, rids in groups.items()}
            if any(not v or any(s is None for s in v) for v in st.values()):
                return None
            ids = {tuple(s[0]) for v in st.values() for s in v}
            if len(ids) != 1:
                raise RuntimeError(f'{size} {name} {metric}: item ids differ')
            score = next(iter(st.values()))[0][2]
            point, lo, hi = bootstrap({g: [s[1] for s in v] for g, v in st.items()}, score, stat, args.n_boot)
            row = {'size': size, 'contrast': name, 'metric': metric, 'value': point, 'ci_low': lo, 'ci_high': hi,
                   'threshold': threshold, 'rule': rule}
            contrasts.append(row)
            return row

        def diff(a, b):
            return lambda m: m[a] - m[b]

        g = {c: runs(size, c) for c in ('U', 'T', 'T5', 'T+R', 'N', 'N+R', 'T_S', 'N-X', 'T+X', 'T_B', 'RS')}
        for metric in metrics:
            for cell in ('T+R', 'N', 'N+R'):
                contrast(f'{cell} - T', metric, {'a': g[cell], 'b': g['T']}, diff('a', 'b'))
            contrast('T+R - T5', metric, {'a': g['T+R'], 'b': g['T5']}, diff('a', 'b'))
            contrast('N+R - T+R', metric, {'a': g['N+R'], 'b': g['T+R']}, diff('a', 'b'))
            contrast('N+R - N', metric, {'a': g['N+R'], 'b': g['N']}, diff('a', 'b'))
            if len(g['T_S']) == 3:  # exploratory step-matched control
                contrast('T_S - T', metric, {'a': g['T_S'], 'b': g['T']}, diff('a', 'b'))
                contrast('N - T_S', metric, {'a': g['N'], 'b': g['T_S']}, diff('a', 'b'))
            for a_, b_ in (('N', 'N-X'), ('T+X', 'T'), ('T_B', 'T'), ('N', 'T_B')):  # attribution controls
                if len(g[a_]) == 3 and len(g[b_]) == 3:
                    contrast(f'{a_} - {b_}', metric, {'a': g[a_], 'b': g[b_]}, diff('a', 'b'))
        if len(g['RS']) == 3:  # exploratory CI for P8 (review Q8): (N+R - T) - (RS - T) = N+R - RS
            for metric in P8_METRICS:
                contrast('RS - T', metric, {'a': g['RS'], 'b': g['T']}, diff('a', 'b'))
                contrast('P8 margin', metric, {'a': g['N+R'], 'r': g['RS'], 't': g['T']},
                         lambda m: (m['a'] - m['t']) - (m['r'] - m['t']), 0.0, 'p8-margin')
        for metric in ('belebele_ru_acc', 'belebele_en_acc', 'lcb_lpr'):
            for cell in ('T+R', 'N+R'):
                contrast(f'recovery {cell}', metric, {'c': g[cell], 't': g['T'], 'u': g['U']},
                         lambda m: (m['c'] - m['t']) / (m['u'] - m['t']) if m['u'] != m['t'] else float('nan'),
                         0.5, 'recovery')

    def find(size, name, metric):
        return next((r for r in contrasts if (r['size'], r['contrast'], r['metric']) == (size, name, metric)), None)

    def cellmean(size, cell, metric):
        return next((r['mean'] for r in cells_rows if (r['size'], r['cell'], r['metric']) == (size, cell, metric)),
                    None)

    verdicts = []
    for size in SIZES:
        # P6 guardrail and FLORES+ fallback (the judge win rate is decided in P2-J1)
        r = find(size, 'N - T', 'kazmmlu_acc')
        if r:
            verdicts.append({'size': size, 'hypothesis': 'P6 guardrail', 'test': 'KazMMLU N - T CI low > -2',
                             'value': r['value'], 'ci_low': r['ci_low'], 'ci_high': r['ci_high'],
                             'met': r['ci_low'] > -2})
        r = find(size, 'N - T', 'flores_en_kk_chrfpp')
        if r:
            verdicts.append({'size': size, 'hypothesis': 'P6 fallback', 'test': 'FLORES+ en-kk chrF++ N - T >= 1, CI > 0',
                             'value': r['value'], 'ci_low': r['ci_low'], 'ci_high': r['ci_high'],
                             'met': r['value'] >= 1 and r['ci_low'] > 0})
        for cell in ('T+R', 'N+R'):
            for metric in ('belebele_ru_acc', 'belebele_en_acc', 'lcb_lpr'):
                rec_, d = find(size, f'recovery {cell}', metric), find(size, f'{cell} - T', metric)
                if rec_ and d:
                    verdicts.append({'size': size, 'hypothesis': f'P7 {cell}',
                                     'test': f'{metric}: recovery >= 0.5 and {cell} - T CI > 0',
                                     'value': rec_['value'], 'ci_low': rec_['ci_low'], 'ci_high': rec_['ci_high'],
                                     'diff': d['value'], 'diff_ci_low': d['ci_low'], 'diff_ci_high': d['ci_high'],
                                     'met': rec_['value'] >= 0.5 and d['ci_low'] > 0})
            lat = cellmean(size, cell, 'latin_kken')
            if lat is not None:
                verdicts.append({'size': size, 'hypothesis': f'P7 {cell}', 'test': 'kk-en Latin-script share >= 80%',
                                 'value': lat, 'met': lat >= 80})
        for metric in ('belebele_ru_acc', 'lcb_lpr'):
            r, thr = find(size, 'N+R - T', metric), P8_THRESH[(size, metric)]
            if r:
                verdicts.append({'size': size, 'hypothesis': 'P8', 'test': f'{metric}: N+R - T > {thr}, CI > 0',
                                 'value': r['value'], 'ci_low': r['ci_low'], 'ci_high': r['ci_high'],
                                 'met': r['value'] > thr and r['ci_low'] > 0})
    out = args.root / 'summary'
    C.write_csv(out / 'p2_cells.csv', cells_rows)
    C.write_csv(out / 'p2_contrasts.csv', contrasts)
    C.write_csv(out / 'p2_verdicts.csv', verdicts)
    for line in missing:
        print('MISSING', line)
    print(f'cells={len(cells_rows)} contrasts={len(contrasts)} verdicts={len(verdicts)} -> {out}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Aggregate evaluated runs into results/summary/{runs,deltas,variants}.csv (scores and IDs only).

- runs.csv: one row per evaluated run (headline metrics, validation loss, cost).
- deltas.csv: per run, the change versus the untuned model of the same size, with a paired bootstrap
  95% CI over items (1,000 resamples), for every metric in METRICS.
- variants.csv: per variant (size, method, rank, learning rate), mean and SD over seeds, and the change
  versus untuned pooled over seeds (same resampled items for every seed and for the base), with its CI,
  its threshold, and whether the claim rule holds (CI excludes 0 and |change| >= threshold).
With --base untuned-4bit --methods qlora (exploratory, Decision Log 2026-11-29 sensitivity batch) the base is
p1-<size>-untuned-4bit and the outputs are deltas_untuned-4bit.csv and variants_untuned-4bit.csv (runs.csv untouched).
Smoke runs (record has smoke=True) are ignored. Never invents a score: a missing file is a missing cell.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'eval'))
from common import RESULTS, read_jsonl  # noqa: E402
import metrics as M  # noqa: E402

# name -> (prediction file(s), statistic kind, scale, threshold in reported units, role)
METRICS = {
    'kazmmlu_acc': (['kazmmlu'], 'correct', 100, 2.0, 'P1 primary'),
    'belebele_kk_acc': (['belebele_kk'], 'correct', 100, 2.0, 'P1 secondary'),
    'belebele_ru_acc': (['belebele_ru'], 'correct', 100, 2.0, 'P4 primary'),
    'belebele_en_acc': (['belebele_en'], 'correct', 100, 2.0, 'P4 primary'),
    'flores_en_kk_chrfpp': (['flores_en_kk'], 'chrf2', 1, 1.0, 'P2 primary'),
    'flores_kk_en_chrfpp': (['flores_kk_en'], 'chrf2', 1, 1.0, 'secondary'),
    'heldout_chrf': (['heldout'], 'chrf0', 1, 1.0, 'P2 secondary'),
    'fidelity_kaz': (['heldout'], 'fidelity', 100, 5.0, 'P2 secondary'),
    'apertium_relative': (['flores_en_kk', 'heldout'], 'apertium', 100, 5.0, 'P5 primary'),
    'lcb_lpr': (['lcb'], 'lpr', 100, 5.0, 'P4 primary'),
    'truncation_rate': (['flores_en_kk', 'flores_kk_en', 'heldout', 'lcb'], 'truncated', 100, None, 'form'),
    'loop_rate_kk': (['flores_en_kk', 'heldout'], 'loop', 100, None, 'exploratory'),
}


def load_records(root: Path, paper1_only: bool = True) -> dict[str, dict]:
    """Finished records by run id. By default Paper 1 only: Paper 2 runs (p2-*, other training data) share model,
    method, rank and rate with Paper 1 cells and would otherwise be pooled into them as extra seeds here.
    p2_compare.py selects its cells by run id and passes paper1_only=False."""
    recs = {}
    for path in sorted(root.glob('*/run_record.json')):
        rec = json.loads(path.read_text(encoding='utf-8'))
        if rec.get('smoke') or not rec.get('metrics'):
            continue
        if paper1_only and (not rec['run_id'].startswith('p1-') or rec.get('train_data', 'p1-translated') != 'p1-translated'):
            continue
        rec['_dir'] = path.parent
        recs[rec['run_id']] = rec
    return recs


def item_stats(run_dir: Path, metric: str, ref_rate: float | None):
    """(item ids, per-item statistics array, score function) or None if a prediction file is missing."""
    files, kind, scale, _, _ = METRICS[metric]
    rows = []
    for f in files:
        path = run_dir / 'predictions' / f'{f}.jsonl'
        if not path.exists():
            return None
        rows += [dict(r, _set=f) for r in read_jsonl(path)]
    ids = [f"{r['_set']}:{r['id']}" for r in rows]
    if kind == 'correct':
        return ids, np.array([r['correct'] for r in rows]), lambda x: scale * M.mean_score(x)
    if kind in ('chrf2', 'chrf0'):
        wo = 2 if kind == 'chrf2' else 0
        stats, _ = M.chrf_stats([r['hyp'] for r in rows], [r['ref'] for r in rows], wo)
        return ids, stats, lambda x: M.chrf_from_stats(x, wo)
    if kind == 'fidelity':
        return ids, np.array([int(r['glotlid'] == 'kaz_Cyrl') for r in rows]), lambda x: scale * M.mean_score(x)
    if kind == 'apertium':
        return ids, np.array([r['apertium'] for r in rows]), lambda x: scale * M.ratio_score(x) / ref_rate
    if kind == 'loop':
        return ids, np.array([M.degenerate_loop(r['hyp'], r['finished']) for r in rows]), \
            lambda x: scale * M.mean_score(x)
    if kind == 'truncated':
        return ids, np.array([int(not r['finished']) for r in rows]), lambda x: scale * M.mean_score(x)
    if kind == 'lpr':
        groups = sorted({(r['source'], r['language']) for r in rows})
        gid = {g: i for i, g in enumerate(groups)}
        langs = sorted({g[1] for g in groups})
        # columns: group index, counted (not skipped), pass
        arr = np.array([[gid[(r['source'], r['language'])], int(r['pass'] is not None), int(r['pass'] or 0)]
                        for r in rows])

        def lpr(x):
            per_lang = {lang: [] for lang in langs}
            for g, (_, lang) in enumerate(groups):
                sel = x[x[:, 0] == g]
                counted = sel[:, 1].sum()
                per_lang[lang].append(sel[:, 2].sum() / counted if counted else 1.0)
            return scale * float(np.mean([np.mean(v) for v in per_lang.values()]))
        return ids, arr, lpr
    raise ValueError(kind)


def _dig(d, keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def headline(rec: dict) -> dict:
    m = rec['metrics']
    pairs = {
        'kazmmlu_acc': ('kazmmlu', 'acc'), 'belebele_kk_acc': ('belebele_kk', 'acc'),
        'belebele_ru_acc': ('belebele_ru', 'acc'), 'belebele_en_acc': ('belebele_en', 'acc'),
        'flores_en_kk_chrfpp': ('flores_en_kk', 'chrfpp'), 'flores_kk_en_chrfpp': ('flores_kk_en', 'chrfpp'),
        'heldout_chrf': ('heldout', 'chrf'), 'fidelity_kaz': ('heldout', 'fidelity_kaz_Cyrl'),
        'kazakh_letter_rate': ('heldout', 'kazakh_letter_rate'), 'apertium_rate': ('apertium', 'rate'),
        'apertium_relative': ('apertium', 'relative'), 'lcb_lpr': ('lcb', 'lpr'),
        'truncation_rate': ('truncation', 'rate'),
    }
    return {k: _dig(m, v) for k, v in pairs.items()}


def base_id(rec: dict, recs: dict, base: str = 'untuned') -> str | None:
    rid = f"p1-{rec['model_key']}-{base}"
    return rid if rid in recs else None


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as handle:
        w = csv.DictWriter(handle, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', type=Path, default=RESULTS)
    parser.add_argument('--n-boot', type=int, default=M.N_BOOT)
    parser.add_argument('--base', default='untuned', help='base run suffix, e.g. untuned-4bit')
    parser.add_argument('--methods', default='', help='comma list of methods to include (default: all)')
    args = parser.parse_args()
    only = set(filter(None, args.methods.split(',')))
    suffix = '' if args.base == 'untuned' else f'_{args.base}'
    recs = load_records(args.root)
    if not recs:
        print(f'no evaluated runs under {args.root}')
        return
    ref_path = args.root / 'reference' / 'apertium_flores_kk_refs.json'
    ref_rate = json.loads(ref_path.read_text())['rate'] if ref_path.exists() else None

    runs = []
    for rid, rec in recs.items():
        row = {'run_id': rid, 'model_key': rec.get('model_key'), 'method': rec['method'], 'rank': rec.get('rank'),
               'alpha': rec.get('alpha'), 'lr': rec.get('lr'), 'seed': rec.get('seed'), 'status': rec.get('status'),
               'val_loss': _dig(rec, ['validation', 'loss']), 'trainable_params': rec.get('trainable_params'),
               'gpu_peak_allocated_gb': rec.get('gpu_peak_allocated_gb'), 'gpu_hours': rec.get('gpu_hours'),
               'tokens_per_s': rec.get('tokens_per_s'), 'adapter_mb': rec.get('adapter_mb'),
               'instance': _dig(rec, ['hardware', 'aws_instance_type']), 'git_commit': rec.get('git_commit')}
        row.update(headline(rec))
        runs.append(row)
    if not suffix:
        write_csv(args.root / 'summary' / 'runs.csv', runs)

    cache: dict = {}

    def stats(rid, metric):
        if (rid, metric) not in cache:
            cache[(rid, metric)] = item_stats(recs[rid]['_dir'], metric, ref_rate)
        return cache[(rid, metric)]

    deltas, groups = [], {}
    for rid, rec in recs.items():
        bid = base_id(rec, recs, args.base)
        if rec['method'].startswith('untuned') or bid is None or (only and rec['method'] not in only):
            continue
        groups.setdefault((rec['model_key'], rec['method'], rec.get('rank'), rec.get('lr')), []).append(rid)
        for metric in METRICS:
            a, b = stats(bid, metric), stats(rid, metric)
            if a is None or b is None or (metric == 'apertium_relative' and ref_rate is None):
                continue
            if a[0] != b[0]:
                raise RuntimeError(f'{rid} vs {bid}: item ids differ for {metric}')
            boot = M.paired_bootstrap(a[1], b[1], b[2], n=args.n_boot)
            deltas.append({'run_id': rid, 'base_run': bid, 'metric': metric, 'value': b[2](b[1]),
                           'base_value': a[2](a[1]), **{k: boot[k] for k in ('delta', 'ci_low', 'ci_high')}})
    if deltas:
        write_csv(args.root / 'summary' / f'deltas{suffix}.csv', deltas)

    variants = []
    for (size, method, rank, lr), rids in sorted(groups.items(), key=lambda kv: str(kv[0])):
        rids = sorted(rids, key=lambda r: recs[r].get('seed') or 0)
        bid = base_id(recs[rids[0]], recs, args.base)
        for metric, (_, _, _, thr, role) in METRICS.items():
            per = [stats(r, metric) for r in rids]
            base = stats(bid, metric)
            if base is None or any(p is None for p in per) or (metric == 'apertium_relative' and ref_rate is None):
                continue
            vals = [p[2](p[1]) for p in per]
            boot = M.paired_bootstrap(base[1], [p[1] for p in per], per[0][2], n=args.n_boot)
            excl = boot['ci_low'] > 0 or boot['ci_high'] < 0
            variants.append({
                'model_key': size, 'method': method, 'rank': rank, 'lr': lr, 'metric': metric, 'role': role,
                'seeds': len(rids), 'seed_ids': ' '.join(str(recs[r].get('seed')) for r in rids),
                'mean': statistics.mean(vals), 'sd': statistics.stdev(vals) if len(vals) > 1 else None,
                'base_value': base[2](base[1]), 'delta': boot['delta'], 'ci_low': boot['ci_low'],
                'ci_high': boot['ci_high'], 'threshold': thr,
                'claim_rule_met': (excl and abs(boot['delta']) >= thr) if thr is not None else None})
    if variants:
        write_csv(args.root / 'summary' / f'variants{suffix}.csv', variants)
    print(f'runs={len(runs)} deltas={len(deltas)} variant-metrics={len(variants)} -> {args.root / "summary"}')


if __name__ == '__main__':
    main()

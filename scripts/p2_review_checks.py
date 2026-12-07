#!/usr/bin/env python3
"""Paper 2 reanalyses after the independent review of 2026-12-07 (exploratory; vault Decision Log 2026-12-07).

Existing predictions and run records only; scores and counts, no text printed. Writes
results/summary/p2_review_checks.json with:
  a_nx_minus_t        N-X - T (N without its translation rows against T): item-bootstrap contrasts
  b_replay            replay effect within each data source (T+R - T, N+R - N) and their difference
  c_seeds             per-seed cell values, and for each named check the seed-paired differences (seed k with
                      seed k), their range, how many of 3 are on the threshold's side, and whether the two cells'
                      seed ranges are disjoint
  d_kken_language     GlotLID labels of the kk->en outputs per cell (mean share over seeds)
  e_native_form       native-set loop and length-limit rates per cell (a loop is a subset of the length-limit hits)
  f_tokens            training tokens and loss tokens per cell (run records, seed 1)
  g_low_rate          T at 5e-4 (Paper 1 runs) against T and T+R

  python -I scripts/p2_review_checks.py
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'eval'))
import compare_runs as C  # noqa: E402
import metrics as M  # noqa: E402
import p2_compare as P  # noqa: E402
from common import RESULTS, read_jsonl  # noqa: E402

CELLS = ('U', 'T', 'T5', 'T+R', 'N', 'N+R', 'T_S', 'T_B', 'N-X', 'T+X')
KEY = ('flores_en_kk_chrfpp', 'kazmmlu_acc', 'belebele_kk_acc', 'belebele_ru_acc', 'belebele_en_acc', 'lcb_lpr',
       'latin_kken', 'flores_kk_en_chrfpp', 'fidelity_kaz', 'native_loop', 'native_truncation')


def main() -> None:
    recs = C.load_records(RESULTS, paper1_only=False)
    ref_path = RESULTS / 'reference' / 'apertium_flores_kk_refs.json'
    ref_rate = json.loads(ref_path.read_text())['rate'] if ref_path.exists() else None
    cache: dict = {}

    def stats(rid, metric):
        if (rid, metric) not in cache:
            d = recs[rid]['_dir']
            cache[(rid, metric)] = P.extra_stats(d, metric) if metric in P.EXTRA else C.item_stats(d, metric, ref_rate)
        return cache[(rid, metric)]

    def runs(size, cell):
        if cell == 'U':
            return [f'p1-{size}-untuned']
        rids = [P.CELLS[cell].format(s=size, k=k) for k in P.SEEDS]
        assert all(r in recs for r in rids), (size, cell)
        return rids

    def seedvals(size, cell, metric):
        return [s[2](s[1]) for s in (stats(r, metric) for r in runs(size, cell))]

    def contrast(size, metric, groups, stat):
        st = {g: [stats(r, metric) for r in runs(size, c)] for g, c in groups.items()}
        assert len({tuple(s[0]) for v in st.values() for s in v}) == 1, (size, metric, 'item ids differ')
        score = next(iter(st.values()))[0][2]
        point, lo, hi = P.bootstrap({g: [s[1] for s in v] for g, v in st.items()}, score, stat, M.N_BOOT)
        return {'value': point, 'ci_low': lo, 'ci_high': hi}

    out: dict = {k: {} for k in ('a_nx_minus_t', 'b_replay', 'c_seeds', 'd_kken_language', 'e_native_form',
                                 'f_tokens', 'g_low_rate')}
    for size in P.SIZES:
        # (a) N-X - T
        out['a_nx_minus_t'][size] = {
            m: contrast(size, m, {'a': 'N-X', 'b': 'T'}, lambda v: v['a'] - v['b'])
            for m in ('flores_en_kk_chrfpp', 'fidelity_kaz', 'native_loop', 'kazmmlu_acc', 'belebele_ru_acc')}
        # (b) replay within source, and the difference of the two replay effects
        out['b_replay'][size] = {}
        for m in ('belebele_ru_acc', 'belebele_en_acc', 'kazmmlu_acc', 'lcb_lpr', 'latin_kken',
                  'flores_kk_en_chrfpp', 'flores_en_kk_chrfpp'):
            out['b_replay'][size][m] = {
                'T+R - T': contrast(size, m, {'a': 'T+R', 'b': 'T'}, lambda v: v['a'] - v['b']),
                'N+R - N': contrast(size, m, {'a': 'N+R', 'b': 'N'}, lambda v: v['a'] - v['b']),
                'difference (N+R - N) - (T+R - T)': contrast(
                    size, m, {'nr': 'N+R', 'n': 'N', 'tr': 'T+R', 't': 'T'},
                    lambda v: (v['nr'] - v['n']) - (v['tr'] - v['t']))}
        # (c) seeds
        vals = {c: {m: seedvals(size, c, m) for m in KEY} for c in CELLS}
        sd = {c: {m: (statistics.stdev(v) if len(v) > 1 else None) for m, v in d.items()} for c, d in vals.items()}

        def paired(a, b, metric, threshold, above=True):
            d = [x - y for x, y in zip(vals[a][metric], vals[b][metric])]
            ok = sum((x >= threshold) if above else (x <= threshold) for x in d)
            lo_a, hi_a, lo_b, hi_b = min(vals[a][metric]), max(vals[a][metric]), min(vals[b][metric]), \
                max(vals[b][metric])
            return {'seed_paired_diffs': d, 'min': min(d), 'max': max(d), 'threshold': threshold,
                    'seeds_on_threshold_side': ok, 'seed_ranges_disjoint': lo_a > hi_b or hi_a < lo_b}

        def level(cell, metric, threshold):
            v = vals[cell][metric]
            return {'seed_values': v, 'threshold': threshold, 'seeds_at_or_above': sum(x >= threshold for x in v)}

        def recovery(cell, metric):
            u = vals['U'][metric][0]
            r = [(c - t) / (u - t) for c, t in zip(vals[cell][metric], vals['T'][metric])]
            return {'seed_paired_recovery': r, 'threshold': 0.5, 'seeds_at_or_above': sum(x >= 0.5 for x in r)}

        checks = {
            'P6 fallback: N - T en->kk >= 1': paired('N', 'T', 'flores_en_kk_chrfpp', 1.0),
            'P6 guardrail: N - T KazMMLU >= -2': paired('N', 'T', 'kazmmlu_acc', -2.0),
            'N-X - T en->kk >= 1': paired('N-X', 'T', 'flores_en_kk_chrfpp', 1.0),
            'T+X - T en->kk >= 1': paired('T+X', 'T', 'flores_en_kk_chrfpp', 1.0),
            'N - T_B en->kk >= 1': paired('N', 'T_B', 'flores_en_kk_chrfpp', 1.0),
            'N - T_B fidelity > 0': paired('N', 'T_B', 'fidelity_kaz', 0.0),
            'N - T_B native loop < 0': paired('N', 'T_B', 'native_loop', 0.0, above=False),
            'N - T native loop < 0': paired('N', 'T', 'native_loop', 0.0, above=False),
            'N - T_B Belebele-ru > 0': paired('N', 'T_B', 'belebele_ru_acc', 0.0),
            'N - T_S Belebele-ru > 0': paired('N', 'T_S', 'belebele_ru_acc', 0.0),
            'T_S - T Belebele-ru > 0': paired('T_S', 'T', 'belebele_ru_acc', 0.0),
            'T_B - T Belebele-ru > 0': paired('T_B', 'T', 'belebele_ru_acc', 0.0),
            'T_S - T Belebele-en > 0': paired('T_S', 'T', 'belebele_en_acc', 0.0),
            'T_B - T Belebele-en > 0': paired('T_B', 'T', 'belebele_en_acc', 0.0),
            'T_S - T LPR > 0': paired('T_S', 'T', 'lcb_lpr', 0.0),
            'T_B - T LPR > 0': paired('T_B', 'T', 'lcb_lpr', 0.0),
            'N-X - N Latin kk->en > 0': paired('N-X', 'N', 'latin_kken', 0.0),
            'T5 - T+R Belebele-ru > 0': paired('T5', 'T+R', 'belebele_ru_acc', 0.0),
            'T5 - T+R Belebele-en > 0': paired('T5', 'T+R', 'belebele_en_acc', 0.0),
            'P8: N+R - T Belebele-ru > rsLoRA gain': paired('N+R', 'T', 'belebele_ru_acc',
                                                           P.P8_THRESH[(size, 'belebele_ru_acc')]),
            'P8: N+R - T LPR > rsLoRA gain': paired('N+R', 'T', 'lcb_lpr', P.P8_THRESH[(size, 'lcb_lpr')]),
        }
        for cell in ('T+R', 'N+R'):
            checks[f'P7 Latin kk->en >= 80: {cell}'] = level(cell, 'latin_kken', 80.0)
            for m in ('belebele_ru_acc', 'belebele_en_acc', 'lcb_lpr'):
                checks[f'P7 recovery >= 0.5: {cell} {m}'] = recovery(cell, m)
        out['c_seeds'][size] = {'seed_values': vals, 'seed_sd': sd, 'checks': checks}
        # (d) language of the kk->en outputs
        lang = {}
        for cell in CELLS:
            shares = []
            for rid in runs(size, cell):
                rows = list(read_jsonl(recs[rid]['_dir'] / 'predictions' / 'flores_kk_en.jsonl'))
                c = Counter(M.glotlid_label(r['hyp']) for r in rows)
                n = len(rows)
                top = {k: 100 * c[k] / n for k in ('eng_Latn', 'kaz_Cyrl', 'rus_Cyrl')}
                top['other'] = 100 - sum(top.values())
                shares.append(top)
            lang[cell] = {k: statistics.mean(s[k] for s in shares) for k in shares[0]}
        out['d_kken_language'][size] = lang
        # (e) native-set form
        out['e_native_form'][size] = {c: {'loop': statistics.mean(vals[c]['native_loop']),
                                          'length_limit': statistics.mean(vals[c]['native_truncation'])}
                                      for c in CELLS}
        # (f) tokens
        tok = {}
        for cell in CELLS:
            if cell == 'U':
                continue
            rec = recs[runs(size, cell)[0]]
            tok[cell] = {'train_tokens': rec.get('train_tokens'), 'loss_tokens': rec.get('train_loss_tokens'),
                         'rows': (rec.get('dataset_revision') or {}).get('rows')}
        out['f_tokens'][size] = tok
        # (g) low rate
        out['g_low_rate'][size] = {
            m: {'T5 - T': contrast(size, m, {'a': 'T5', 'b': 'T'}, lambda v: v['a'] - v['b']),
                'T5 - T+R': contrast(size, m, {'a': 'T5', 'b': 'T+R'}, lambda v: v['a'] - v['b']),
                'T5 mean': statistics.mean(seedvals(size, 'T5', m))}
            for m in ('belebele_ru_acc', 'belebele_en_acc', 'kazmmlu_acc', 'lcb_lpr', 'flores_en_kk_chrfpp',
                      'latin_kken')}
    path = RESULTS / 'summary' / 'p2_review_checks.json'
    path.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print(f'wrote {path}')


if __name__ == '__main__':
    main()

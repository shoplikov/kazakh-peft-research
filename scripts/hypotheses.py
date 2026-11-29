"""Paper 1 hypothesis checks and note tables, computed from results/summary/*.csv and run records.

Reads only files written by compare_runs.py and train/eval; prints Markdown for the experiment notes.
Usage: python -I scripts/hypotheses.py [runs|results|tests|cost] [--models 0.6b,1.7b] [--ranks 16]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
CHOSEN = {'lora': 0.002, 'dora': 0.002, 'qlora': 0.002, 'rslora': 0.0005}
METHODS = ['lora', 'rslora', 'dora', 'qlora']
MODELS = ['0.6b', '1.7b', '4b']
CONTRACT = ['run_id', 'seed', 'model_id', 'base_revision', 'dataset_revision', 'method', 'trainable_params',
            'total_params', 'train_tokens', 'walltime_s', 'gpu_peak_allocated_gb', 'gpu_peak_reserved_gb',
            'tokens_per_s', 'metrics', 'git_commit', 'package_versions', 'hardware', 'eval_manifest_sha256']
LABEL = {
    'kazmmlu_acc': 'KazMMLU acc (%)', 'belebele_kk_acc': 'Belebele-kk (%)', 'belebele_ru_acc': 'Belebele-ru (%)',
    'belebele_en_acc': 'Belebele-en (%)', 'flores_en_kk_chrfpp': 'FLORES+ en→kk chrF++',
    'flores_kk_en_chrfpp': 'FLORES+ kk→en chrF++', 'heldout_chrf': 'Held-out chrF',
    'fidelity_kaz': 'Kazakh fidelity (%)', 'apertium_relative': 'Apertium acceptance, relative (%)',
    'lcb_lpr': 'LCB LPR (%)', 'truncation_rate': 'Truncation (%)', 'loop_rate_kk': 'Kazakh loop rate (%)',
}


def variants() -> dict[tuple, dict]:
    out = {}
    for r in csv.DictReader(open(RES / 'summary' / 'variants.csv', encoding='utf-8')):
        if r['seeds'] != '3' or abs(float(r['lr']) - CHOSEN[r['method']]) > 1e-12:
            continue
        out[(r['model_key'], r['method'], int(r['rank']), r['metric'])] = r
    return out


def records() -> list[dict]:
    recs = []
    for f in sorted(glob.glob(str(RES / 'p1-*-s[123]' / 'run_record.json'))):
        d = json.load(open(f, encoding='utf-8'))
        if d.get('method') in CHOSEN and abs(d.get('lr', 0) - CHOSEN[d['method']]) < 1e-12 and not d.get('smoke'):
            recs.append(d)
    return recs


def f(x, nd=2):
    return f'{float(x):.{nd}f}'


def cell(v, metric):
    r = v[metric]
    return f"{f(r['mean'], 1)} ± {f(r['sd'], 1)}"


def delta(r):
    return f"{float(r['delta']):+.1f} [{float(r['ci_low']):+.1f}, {float(r['ci_high']):+.1f}]"


def cmd_runs(models, ranks):
    print('| run_id | model | method | rank | seed | lr | git commit | trainable params | GPU-hours | peak VRAM (GB) | status |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for d in records():
        if d['model_key'] not in models or d['rank'] not in ranks:
            continue
        miss = [k for k in CONTRACT if d.get(k) in (None, '', [], {})]
        status = d['status'] if not miss else 'incomplete: ' + ','.join(miss)
        gc = d['git_commit']
        gcs = f"`{gc[:7]}…+code:{gc.split('code:')[1][:8]}`" if 'code:' in gc else f'`{gc[:7]}`'
        print(f"| {d['run_id']} | {d['model_key']} | {d['method']} | {d['rank']} | {d['seed']} | {d['lr']} | {gcs} | "
              f"{d['trainable_params']:,} | {d['gpu_hours']:.3f} | {d['gpu_peak_allocated_gb']:.2f} | {status} |")


def cmd_results(models, ranks):
    v = variants()
    metrics = list(LABEL)
    for m in models:
        for rank in ranks:
            keys = [(m, meth, rank) for meth in METHODS if (m, meth, rank, 'kazmmlu_acc') in v]
            if not keys:
                continue
            print(f'\n**{m}, r = {rank}: mean ± SD over 3 seeds, and change vs untuned [95% CI]**\n')
            print('| Metric | untuned | ' + ' | '.join(k[1] for k in keys) + ' |')
            print('|---|---|' + '---|' * len(keys))
            for met in metrics:
                rows = [v.get(k + (met,)) for k in keys]
                if rows[0] is None:
                    continue
                base = f(rows[0]['base_value'], 1)
                cells = [f"{f(r['mean'], 1)} ± {f(r['sd'] or 0, 1)}<br>{delta(r)}" for r in rows]
                print(f'| {LABEL[met]} | {base} | ' + ' | '.join(cells) + ' |')


def cmd_tests():
    v = variants()
    g = lambda m, meth, r, met: v[(m, meth, r, met)]
    d = lambda m, meth, r, met: float(g(m, meth, r, met)['delta'])
    ci = lambda m, meth, r, met: (float(g(m, meth, r, met)['ci_low']), float(g(m, meth, r, met)['ci_high']))
    cells = [(m, meth, 16) for m in MODELS for meth in METHODS] + \
            [(m, 'lora', r) for m in ['0.6b', '1.7b'] for r in (4, 64)]

    print('### P1a: KazMMLU change < 2 points (falsified by |Δ| ≥ 2 with CI excluding 0)')
    print('| Variant | Δ KazMMLU [CI] | falsifies P1a? |\n|---|---|---|')
    fals = 0
    for c in cells:
        lo, hi = ci(*c, 'kazmmlu_acc')
        x = abs(d(*c, 'kazmmlu_acc')) >= 2 and (lo > 0 or hi < 0)
        fals += x
        print(f"| {c[0]} {c[1]} r{c[2]} | {delta(g(*c, 'kazmmlu_acc'))} | {'yes' if x else 'no'} |")
    print(f'\nP1a falsified in {fals} of {len(cells)} variants.\n')

    print('### P1b: Belebele-kk changes more than KazMMLU (|Δ|), per scale')
    print('| Variant | |Δ Belebele-kk| | |Δ KazMMLU| | larger? |\n|---|---|---|---|')
    for c in cells:
        a, b = abs(d(*c, 'belebele_kk_acc')), abs(d(*c, 'kazmmlu_acc'))
        print(f'| {c[0]} {c[1]} r{c[2]} | {a:.1f} | {b:.1f} | {"yes" if a > b else "no"} |')
    print()

    print('### P2: generation improves (Δ > 0 with CI > 0); claim rule adds the threshold')
    print('| Variant | FLORES+ en→kk | held-out chrF | Kazakh fidelity |\n|---|---|---|---|')
    for c in cells:
        out = []
        for met, thr in (('flores_en_kk_chrfpp', 1), ('heldout_chrf', 1), ('fidelity_kaz', 5)):
            r = g(*c, met)
            lo = float(r['ci_low'])
            tag = 'up, rule met' if lo > 0 and float(r['delta']) >= thr else 'up (CI>0), below threshold' if lo > 0 \
                else 'down (CI<0)' if float(r['ci_high']) < 0 else 'no change'
            out.append(f'{delta(r)} {tag}')
        print(f'| {c[0]} {c[1]} r{c[2]} | ' + ' | '.join(out) + ' |')
    print()

    print('### P3: method spread vs seed SD on primary metrics (r = 16)')
    prim = ['kazmmlu_acc', 'flores_en_kk_chrfpp', 'apertium_relative', 'belebele_ru_acc', 'belebele_en_acc', 'lcb_lpr']
    print('| Scale | Metric | best | worst | spread | pooled SD | spread / SD | best beats each other by > 2 own-SD? |')
    print('|---|---|---|---|---|---|---|---|')
    for m in MODELS:
        for met in prim:
            means = {meth: float(g(m, meth, 16, met)['mean']) for meth in METHODS}
            sds = {meth: float(g(m, meth, 16, met)['sd'] or 0) for meth in METHODS}
            best = max(means, key=means.get)
            worst = min(means, key=means.get)
            pooled = st.mean(s ** 2 for s in sds.values()) ** 0.5
            beats = all(means[best] - means[o] > 2 * max(sds[best], sds[o]) for o in METHODS if o != best)
            print(f'| {m} | {LABEL[met]} | {best} {means[best]:.1f} | {worst} {means[worst]:.1f} | '
                  f'{means[best] - means[worst]:.1f} | {pooled:.2f} | {(means[best] - means[worst]) / pooled:.1f} | '
                  f'{"yes" if beats else "no"} |')
    print()

    print('### P4: retention (Belebele-ru/en within ±1 point; LPR falls; effect grows with rank)')
    print('| Variant | Δ Belebele-ru | Δ Belebele-en | Δ LCB LPR |\n|---|---|---|---|')
    for c in cells:
        print(f"| {c[0]} {c[1]} r{c[2]} | {delta(g(*c, 'belebele_ru_acc'))} | {delta(g(*c, 'belebele_en_acc'))} | "
              f"{delta(g(*c, 'lcb_lpr'))} |")
    print('\nRank trend (LoRA, Δ LCB LPR, r = 4 / 16 / 64):')
    for m in ['0.6b', '1.7b']:
        xs = [d(m, 'lora', r, 'lcb_lpr') for r in (4, 16, 64)]
        mono = xs[0] > xs[1] > xs[2]
        print(f'- {m}: ' + ' / '.join(f'{x:+.1f}' for x in xs) + f" → {'monotone (falls more with rank)' if mono else 'not monotone'}")
    print()

    print('### P5: Apertium acceptance (relative to references) rises (Δ ≥ 5 with CI > 0)')
    print('| Variant | untuned | Δ [CI] | rule met? |\n|---|---|---|---|')
    for c in cells:
        r = g(*c, 'apertium_relative')
        print(f"| {c[0]} {c[1]} r{c[2]} | {f(r['base_value'], 1)} | {delta(r)} | {r['claim_rule_met']} |")


def cmd_cost():
    rows = {}
    for d in records():
        rows.setdefault((d['model_key'], d['method'], d['rank']), []).append(d)
    print('| Scale | Method | Rank | Trainable params | Peak VRAM (GB) | GPU-h per run | Tokens/s | Adapter MB |')
    print('|---|---|---|---|---|---|---|---|')
    for k in sorted(rows, key=lambda k: (MODELS.index(k[0]), k[2], METHODS.index(k[1]))):
        rs = rows[k]
        mean = lambda key: st.mean(r[key] for r in rs)
        sd = lambda key: st.stdev([r[key] for r in rs]) if len(rs) > 1 else 0
        print(f"| {k[0]} | {k[1]} | {k[2]} | {rs[0]['trainable_params']:,} | {mean('gpu_peak_allocated_gb'):.2f} | "
              f"{mean('gpu_hours'):.2f} ± {sd('gpu_hours'):.2f} | {mean('tokens_per_s'):.0f} | {mean('adapter_mb'):.1f} |")
    print(f'\nRuns counted: {sum(len(v) for v in rows.values())}; seeds per cell: '
          f'{sorted({len(v) for v in rows.values()})}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['runs', 'results', 'tests', 'cost'])
    ap.add_argument('--models', default='0.6b,1.7b,4b')
    ap.add_argument('--ranks', default='4,16,64')
    a = ap.parse_args()
    ms, rk = a.models.split(','), [int(x) for x in a.ranks.split(',')]
    {'runs': lambda: cmd_runs(ms, rk), 'results': lambda: cmd_results(ms, rk),
     'tests': cmd_tests, 'cost': cmd_cost}[a.cmd]()

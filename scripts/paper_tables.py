"""Paper 1 tables T2 (1.7B results) and T3 (cost) as Markdown, from variants.csv and run records.

T2: mean ± SD over 3 seeds at 1.7B, r = 16, frozen learning rates; bold = the change versus untuned meets the
pre-registered claim rule (CI excludes 0 and passes the threshold). T3: GPU-hours and peak allocated memory per run.
Usage: python -I scripts/paper_tables.py
"""
import csv
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hypotheses import CHOSEN, METHODS, records, variants  # noqa: E402

NAMES = {'lora': 'LoRA', 'rslora': 'rsLoRA', 'dora': 'DoRA', 'qlora': 'QLoRA'}
T2 = [('kazmmlu_acc', 'KazMMLU (%)'), ('belebele_kk_acc', 'Belebele kk (%)'), ('flores_en_kk_chrfpp', 'FLORES+ en→kk chrF++'),
      ('heldout_chrf', 'Held-out chrF'), ('fidelity_kaz', 'Kazakh fidelity (%)'), ('apertium_relative', 'Analyzer acc., rel. (%)'),
      ('belebele_ru_acc', 'Belebele ru (%)'), ('belebele_en_acc', 'Belebele en (%)'), ('flores_kk_en_chrfpp', 'FLORES+ kk→en chrF++'),
      ('lcb_lpr', 'LCB LPR ru/en (%)')]
v = variants()
print('| Metric | Untuned | ' + ' | '.join(NAMES[m] for m in METHODS) + ' |')
print('|---|---|' + '---|' * len(METHODS))
for met, lab in T2:
    rs = [v[('1.7b', m, 16, met)] for m in METHODS]
    cells = []
    for r in rs:
        c = f"{float(r['mean']):.1f} ± {float(r['sd']):.1f}"
        cells.append(f'**{c}**' if r['claim_rule_met'] == 'True' else c)
    print(f"| {lab} | {float(rs[0]['base_value']):.1f} | " + ' | '.join(cells) + ' |')
print()
rows = {}
for d in records():
    if d['rank'] == 16:
        rows.setdefault((d['model_key'], d['method']), []).append(d)
print('| Model | Variant | Trainable params (M) | GPU-hours per run | Peak memory (GB) |')
print('|---|---|---|---|---|')
for m in ['0.6b', '1.7b', '4b']:
    for meth in METHODS:
        rs = rows[(m, meth)]
        print(f"| {m.upper()} | {NAMES[meth]} | {rs[0]['trainable_params'] / 1e6:.2f} | "
              f"{st.mean(r['gpu_hours'] for r in rs):.2f} | {st.mean(r['gpu_peak_allocated_gb'] for r in rs):.2f} |")

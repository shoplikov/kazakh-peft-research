"""Paper 1 tables T2 (1.7B results, wide) and T3 (cost) as Markdown, from variants.csv, en_control.csv and run records.

T2: mean ± SD over 3 seeds at 1.7B, r = 16. Columns: untuned; the four variants at their selected learning rates;
the exploratory three-seed runs at 5e-4 (LoRA, DoRA, QLoRA); and, once results/summary/en_control.csv exists, the
exploratory control E (LoRA on the English originals) at 2e-3 and 5e-4. Bold = the change versus untuned meets the
pre-registered claim rule (CI excludes 0 and passes the threshold). T3: GPU-hours and peak allocated memory per run
(the paper gives these numbers in its text).
Usage: python -I scripts/paper_tables.py
"""
import csv
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hypotheses import CHOSEN, METHODS, records, variants  # noqa: E402

NAMES = {'lora': 'LoRA', 'rslora': 'rsLoRA', 'dora': 'DoRA', 'qlora': 'QLoRA'}
T2 = [('kazmmlu_acc', 'KazMMLU (%)'), ('belebele_kk_acc', 'Belebele-kk (%)'), ('flores_en_kk_chrfpp', 'en→kk chrF++'),
      ('heldout_chrf', 'Held-out chrF'), ('fidelity_kaz', 'Kazakh fidelity (%)'), ('apertium_relative', 'Analyzer acceptance (%)'),
      ('belebele_ru_acc', 'Belebele-ru (%)'), ('belebele_en_acc', 'Belebele-en (%)'), ('flores_kk_en_chrfpp', 'kk→en chrF++'),
      ('lcb_lpr', 'LPR (%)')]
SIZE = '1.7b'
LOW = 5e-4  # exploratory matched-rate columns (three seeds)
THRESHOLD = {'kazmmlu_acc': 2.0, 'belebele_kk_acc': 2.0, 'belebele_ru_acc': 2.0, 'belebele_en_acc': 2.0,
             'flores_en_kk_chrfpp': 1.0, 'flores_kk_en_chrfpp': 1.0, 'heldout_chrf': 1.0, 'fidelity_kaz': 5.0,
             'apertium_relative': 5.0, 'lcb_lpr': 5.0}


def cell(mean, sd, bold):
    c = f'{float(mean):.1f} ± {float(sd):.1f}'
    return f'**{c}**' if bold else c


def all_variants():
    """Every three-seed row of variants.csv, keyed by (size, method, rank, lr, metric): hypotheses.variants()
    keeps the selected rates only."""
    path = Path(__file__).resolve().parents[1] / 'results' / 'summary' / 'variants.csv'
    with path.open(encoding='utf-8') as handle:
        return {(r['model_key'], r['method'], int(float(r['rank'])), float(r['lr']), r['metric']): r
                for r in csv.DictReader(handle) if r['seeds'] == '3'}


def en_control():
    """Control E rows at SIZE by (rate, metric), or {} until results/summary/en_control.csv has three seeds."""
    path = Path(__file__).resolve().parents[1] / 'results' / 'summary' / 'en_control.csv'
    if not path.exists():
        return {}
    with path.open(encoding='utf-8') as handle:
        return {(r['lr'], r['metric']): r for r in csv.DictReader(handle) if r['size'] == SIZE and r['seeds_E'] == '3'}


v = variants()
va = all_variants()
en = en_control()
low = [m for m in METHODS if m != 'rslora' and (SIZE, m, 16, LOW, T2[0][0]) in va]
e_rates = [r for r in ('2e-3', '5e-4') if (r, T2[0][0]) in en]
head = ['Metric', 'Untuned'] + [f"{NAMES[m]}<br>{CHOSEN[m]:g}".replace('0.002', '2e-3').replace('0.0005', '5e-4') for m in METHODS]
head += [f'{NAMES[m]}<br>5e-4' for m in low] + [f'E<br>{r}' for r in e_rates]
print('| ' + ' | '.join(head) + ' |')
print('|' + '---|' * len(head))
for met, lab in T2:
    rs = [v[(SIZE, m, 16, met)] for m in METHODS]
    cells = [cell(r['mean'], r['sd'], r['claim_rule_met'] == 'True') for r in rs]
    cells += [cell(r['mean'], r['sd'], r['claim_rule_met'] == 'True') for r in (va[(SIZE, m, 16, LOW, met)] for m in low)]
    for rate in e_rates:
        r = en[(rate, met)]
        hit = (float(r['E-U_lo']) > 0 or float(r['E-U_hi']) < 0) and abs(float(r['E-U'])) >= THRESHOLD[met]
        cells.append(cell(r['E_mean'], r['E_sd'], hit))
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

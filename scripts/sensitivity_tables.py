#!/usr/bin/env python3
"""Paper 1 exploratory sensitivity tables (Decision Log 2026-11-29, sensitivity batch; not pre-registered).

lr:    LoRA r16 at the frozen rate (2e-3) and at 5e-4, per size, from results/summary/variants.csv.
quant: QLoRA r16 versus the untuned base in bf16 and in 4-bit NF4, from variants.csv and
       variants_untuned-4bit.csv (compare_runs.py --base untuned-4bit --methods qlora).
Cells: mean ± SD over seeds, and the change versus the base with its pooled paired-bootstrap 95% CI.
Prints Markdown only; scores and IDs only.
matched: every variant at 5e-4 next to the frozen rates (Decision Log 2026-12-05, review M2).
Usage: python -I scripts/sensitivity_tables.py {lr,quant,matched}
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS  # noqa: E402

S = RESULTS / 'summary'
METRICS = [('kazmmlu_acc', 'KazMMLU acc (%)'), ('belebele_kk_acc', 'Belebele-kk (%)'),
           ('belebele_ru_acc', 'Belebele-ru (%)'), ('belebele_en_acc', 'Belebele-en (%)'),
           ('flores_en_kk_chrfpp', 'FLORES+ en→kk chrF++'), ('flores_kk_en_chrfpp', 'FLORES+ kk→en chrF++'),
           ('heldout_chrf', 'Held-out chrF'), ('fidelity_kaz', 'Kazakh fidelity (%)'),
           ('apertium_relative', 'Apertium acceptance, relative (%)'), ('lcb_lpr', 'LCB LPR (%)'),
           ('truncation_rate', 'Truncation (%)'), ('loop_rate_kk', 'Kazakh loop rate (%)')]
SIZES = ['0.6b', '1.7b', '4b']


def load(name: str) -> dict:
    return {(r['model_key'], r['method'], r['rank'], float(r['lr']), r['metric']): r
            for r in csv.DictReader((S / name).open(encoding='utf-8'))}


def cell(r: dict | None) -> str:
    if r is None:
        return '—'
    sd = f" ± {float(r['sd']):.1f}" if r['sd'] else ''
    return (f"{float(r['mean']):.1f}{sd} (n={r['seeds']})<br>{float(r['delta']):+.1f} "
            f"[{float(r['ci_low']):+.1f}, {float(r['ci_high']):+.1f}]")


def lr_table() -> None:
    v = load('variants.csv')
    for size in SIZES:
        print(f'\n**{size}, LoRA r = 16: frozen rate 2e-3 vs 5e-4 (change vs untuned bf16 [95% CI])**\n')
        print('| Metric | untuned | LoRA 2e-3 | LoRA 5e-4 | rsLoRA 5e-4 |')
        print('|---|---|---|---|---|')
        for m, label in METRICS:
            rows = [v.get((size, meth, '16', lr, m)) for meth, lr in (('lora', 0.002), ('lora', 0.0005),
                                                                     ('rslora', 0.0005))]
            base = next((float(r['base_value']) for r in rows if r), None)
            print(f"| {label} | {base:.1f} | " + ' | '.join(cell(r) for r in rows) + ' |')


MATCHED = [('lora', 0.0005), ('rslora', 0.0005), ('dora', 0.0005), ('qlora', 0.0005),
           ('lora', 0.002), ('dora', 0.002), ('qlora', 0.002)]


def matched_table() -> None:
    """All four variants at one rate (5e-4) next to the frozen 2e-3 rates (Decision Log 2026-12-05, review M2)."""
    v = load('variants.csv')
    for size in SIZES:
        rows_by = {(meth, lr): [v.get((size, meth, '16', lr, m)) for m, _ in METRICS] for meth, lr in MATCHED}
        cols = [k for k in MATCHED if any(rows_by[k])]
        if not any(k[1] == 0.0005 and k[0] in ('dora', 'qlora') for k in cols):
            continue
        print(f'\n**{size}, r = 16, every variant at 5e-4 and at its frozen rate '
              f'(mean ± SD (seeds); change vs untuned bf16 [95% CI])**\n')
        print('| Metric | untuned | ' + ' | '.join(f'{meth} {lr:g}' for meth, lr in cols) + ' |')
        print('|---|---|' + '---|' * len(cols))
        for i, (m, label) in enumerate(METRICS):
            rows = [rows_by[k][i] for k in cols]
            base = next((float(r['base_value']) for r in rows if r), None)
            if base is None:
                continue
            print(f"| {label} | {base:.1f} | " + ' | '.join(cell(r) for r in rows) + ' |')


def quant_table() -> None:
    v, q = load('variants.csv'), load('variants_untuned-4bit.csv')
    keys = sorted({(k[0], k[3]) for k in q}, key=lambda t: (SIZES.index(t[0]), -t[1]))
    for size, lr in keys:
        print(f'\n**{size}, QLoRA r = 16 at {lr:g}: change vs untuned bf16 and vs untuned 4-bit NF4 [95% CI]**\n')
        print('| Metric | untuned bf16 | untuned 4-bit | QLoRA vs bf16 | QLoRA vs 4-bit |')
        print('|---|---|---|---|---|')
        for m, label in METRICS:
            a, b = v.get((size, 'qlora', '16', lr, m)), q.get((size, 'qlora', '16', lr, m))
            if a is None or b is None:
                continue
            print(f"| {label} | {float(a['base_value']):.1f} | {float(b['base_value']):.1f} | {cell(a)} | {cell(b)} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('table', choices=['lr', 'quant', 'matched'])
    {'lr': lr_table, 'quant': quant_table, 'matched': matched_table}[ap.parse_args().table]()


if __name__ == '__main__':
    main()

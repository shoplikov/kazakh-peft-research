#!/usr/bin/env python3
"""Paper 1 figures from results/summary/variants.csv (written by scripts/compare_runs.py).

F1: change versus the untuned model per metric (mean over seeds, pooled paired-bootstrap 95% CI), one
    panel per scale, one marker shape and colour per method (r = 16, frozen learning rates).
F2: LoRA rank trade-off: change in Kazakh FLORES+ en->kk chrF++ and in Russian/English retention metrics
    as rank goes 4 -> 16 -> 64, one panel per scale.
Every point comes from variants.csv; a missing variant is a missing point, never an estimate.
PNG at 300 dpi (IEEE: one column 3.5 in, two columns 7.16 in).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VAULT_ASSETS = Path.home() / 'Notes' / 'Thesis' / 'Assets' / 'Paper 1'

# fixed categorical order (validated palette, slots 1-4); shape is the secondary encoding
# shape and fill (filled/open) keep methods apart in grayscale; colour is the redundant encoding
METHODS = [('lora', 'LoRA', '#257de0', 'o', True), ('rslora', 'rsLoRA', '#f47230', 's', False),
           ('dora', 'DoRA', '#00b894', '^', True), ('qlora', 'QLoRA', '#b07800', 'D', False)]
MC = [('kazmmlu_acc', 'KazMMLU'), ('belebele_kk_acc', 'Belebele kk'), ('belebele_ru_acc', 'Belebele ru'),
      ('belebele_en_acc', 'Belebele en')]
GEN = [('flores_en_kk_chrfpp', 'FLORES en→kk'), ('flores_kk_en_chrfpp', 'FLORES kk→en'),
       ('heldout_chrf', 'Held-out chrF'), ('fidelity_kaz', 'Kazakh fidelity'),
       ('apertium_relative', 'Apertium acc.'), ('lcb_lpr', 'LCB LPR ru/en')]
SCALES = [('0.6b', 'Qwen3-0.6B'), ('1.7b', 'Qwen3-1.7B'), ('4b', 'Qwen3-4B-Instruct')]
F2_METRICS = [('flores_en_kk_chrfpp', 'FLORES en→kk chrF++', '#257de0', 'o', '-'),
              ('lcb_lpr', 'LCB line pass rate', '#f47230', 's', '--'),
              ('belebele_ru_acc', 'Belebele ru', '#00b894', '^', ':'),
              ('belebele_en_acc', 'Belebele en', '#b07800', 'D', '-.')]
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'


def style():
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.edgecolor': MUTED,
                         'axes.labelcolor': TEXT, 'xtick.color': MUTED, 'ytick.color': MUTED,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.5,
                         'legend.frameon': False, 'savefig.dpi': 300})


def f1(df: pd.DataFrame, out: Path) -> Path | None:
    metrics = MC + GEN
    scales = [s for s in SCALES if ((df['model_key'] == s[0]) & (df['rank'] == 16)).any()]
    if not scales:
        return None
    fig, axes = plt.subplots(len(scales), 1, figsize=(7.16, 1.7 * len(scales) + 0.4), sharex=True,
                             squeeze=False)
    width = 0.18
    for ax, (key, label) in zip(axes[:, 0], scales):
        sub = df[(df['model_key'] == key) & (df['rank'] == 16)]
        for j, (method, mlabel, colour, marker, filled) in enumerate(METHODS):
            rows = sub[sub['method'] == method].set_index('metric')
            xs, ys, lo, hi = [], [], [], []
            for i, (metric, _) in enumerate(metrics):
                if metric in rows.index:
                    r = rows.loc[metric]
                    xs.append(i + (j - 1.5) * width)
                    ys.append(r['delta'])
                    lo.append(r['delta'] - r['ci_low'])
                    hi.append(r['ci_high'] - r['delta'])
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt=marker, ms=4, color=colour, ecolor=colour,
                            elinewidth=0.8, capsize=0, mec=colour, mew=0.9,
                            mfc=colour if filled else 'white', label=mlabel)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.axvline(len(MC) - 0.5, color=GRID, lw=0.8)
        ax.set_ylabel('Change vs untuned\n(points)')
        ax.set_title(label, loc='left', fontsize=8, color=TEXT)
    axes[-1, 0].set_xticks(range(len(metrics)))
    axes[-1, 0].set_xticklabels([m[1] for m in metrics], rotation=30, ha='right')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(METHODS), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / 'F1_change_vs_untuned.png'
    fig.savefig(path)
    plt.close(fig)
    return path


def f2(df: pd.DataFrame, out: Path) -> Path | None:
    lora = df[df['method'] == 'lora']
    scales = [s for s in SCALES[:2] if (lora['model_key'] == s[0]).any() and lora[lora['model_key'] == s[0]]['rank'].nunique() > 1]
    if not scales:
        return None
    fig, axes = plt.subplots(1, len(scales), figsize=(3.5 if len(scales) == 1 else 7.16, 2.2),
                             sharey=True, squeeze=False)
    for ax, (key, label) in zip(axes[0], scales):
        sub = lora[lora['model_key'] == key]
        for metric, mlabel, colour, marker, ls in F2_METRICS:
            rows = sub[sub['metric'] == metric].sort_values('rank')
            if rows.empty:
                continue
            ax.errorbar(rows['rank'], rows['delta'], yerr=[rows['delta'] - rows['ci_low'], rows['ci_high'] - rows['delta']],
                        fmt=marker, ls=ls, ms=4, lw=1.2, color=colour, elinewidth=0.8, capsize=0,
                        mec=colour, mew=0.9, mfc='white', label=mlabel)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xscale('log', base=2)
        ax.set_xticks([4, 16, 64])
        ax.set_xticklabels(['4', '16', '64'])
        ax.set_xlabel('LoRA rank r (alpha = 2r)')
        ax.set_title(label, loc='left', fontsize=8, color=TEXT)
    axes[0, 0].set_ylabel('Change vs untuned (points)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    path = out / 'F2_rank_tradeoff.png'
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--variants', type=Path, default=ROOT / 'results' / 'summary' / 'variants.csv')
    parser.add_argument('--out', type=Path, default=VAULT_ASSETS)
    args = parser.parse_args()
    if not args.variants.exists():
        sys.exit(f'{args.variants} not found: run scripts/compare_runs.py first')
    df = pd.read_csv(args.variants)
    # keep the pre-registered grid only: frozen learning rates and all three seeds (drops the exploratory
    # one-seed matched-rate runs at 5e-4, which variants.csv also holds)
    chosen = {'lora': 2e-3, 'dora': 2e-3, 'qlora': 2e-3, 'rslora': 5e-4}
    df = df[(df['seeds'] == 3) & ((df['lr'] - df['method'].map(chosen)).abs() < 1e-12)]
    style()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fn in (('F1', f1), ('F2', f2)):
        path = fn(df, args.out)
        print(f'{name}: {path or "no data yet"}')


if __name__ == '__main__':
    main()

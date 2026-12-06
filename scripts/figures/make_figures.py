#!/usr/bin/env python3
"""Paper 1 figures from results/summary/variants.csv (written by scripts/compare_runs.py).

F1: change versus the untuned model per metric (mean over seeds, pooled paired-bootstrap 95% CI), one
    panel per scale, one marker shape and colour per method (r = 16, frozen learning rates).
F2: LoRA rank trade-off: change in Kazakh FLORES+ en->kk chrF++ and in Russian/English retention metrics
    as rank goes 4 -> 16 -> 64, one panel per scale.
Every point comes from variants.csv; a missing variant is a missing point, never an estimate.
Both are drawn at print size for one IEEE column (3.5 in wide, 7 pt text) and saved as PNG at 600 dpi.
F1 is a dot plot with one row per metric; its axis is linear within +-5 points and logarithmic beyond, so that
changes of 2 points and of 50 points are both readable. Its fifth series is exploratory: LoRA at 5e-4.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VAULT_ASSETS = Path.home() / 'Notes' / 'Thesis' / 'Assets' / 'Paper 1'

# fixed categorical order (validated palette, slots 1-4); shape is the secondary encoding
# shape and fill (filled/open) keep methods apart in grayscale; colour is the redundant encoding
METHODS = [('lora', 'LoRA', '#257de0', 'o', True), ('rslora', 'rsLoRA', '#f47230', 's', False),
           ('dora', 'DoRA', '#00b894', '^', True), ('qlora', 'QLoRA', '#b07800', 'D', False)]
# exploratory fifth series of F1: LoRA at the lower rate keeps LoRA's hue (same entity) and gets its own shape
LOW_RATE = ('lora', 'LoRA at 5e-4 (exploratory)', '#257de0', 'x', True)
# rows of F1, top to bottom, in three groups: Kazakh multiple choice, Kazakh generation, Russian/English retention
F1_GROUPS = [[('kazmmlu_acc', 'KazMMLU'), ('belebele_kk_acc', 'Belebele kk')],
             [('flores_en_kk_chrfpp', 'en→kk chrF++'), ('heldout_chrf', 'Held-out chrF'),
              ('fidelity_kaz', 'Kazakh fidelity'), ('apertium_relative', 'Analyzer acc.')],
             [('belebele_ru_acc', 'Belebele ru'), ('belebele_en_acc', 'Belebele en'),
              ('flores_kk_en_chrfpp', 'kk→en chrF++'), ('lcb_lpr', 'LPR ru/en')]]
SCALES = [('0.6b', '0.6B'), ('1.7b', '1.7B'), ('4b', '4B')]
F2_METRICS = [('flores_en_kk_chrfpp', 'en→kk chrF++', '#257de0', 'o', '-'),
              ('lcb_lpr', 'LPR ru/en', '#f47230', 's', '--'),
              ('belebele_ru_acc', 'Belebele ru', '#00b894', '^', ':'),
              ('belebele_en_acc', 'Belebele en', '#b07800', 'D', '-.')]
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
COLUMN = 3.5   # IEEE one-column width in inches: both figures are drawn at print size
LINTHRESH = 5  # F1's axis is linear within +-5 points and logarithmic beyond


def style():
    plt.rcParams.update({'font.family': 'serif', 'font.size': 7, 'axes.edgecolor': MUTED,
                         'axes.labelcolor': TEXT, 'xtick.color': MUTED, 'ytick.color': TEXT,
                         'xtick.labelsize': 6.5, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.5,
                         'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                         'legend.frameon': False, 'savefig.dpi': 600})


def f1(df: pd.DataFrame, out: Path, low: pd.DataFrame | None = None) -> Path | None:
    """Dot plot, one row per metric and one panel per model size. `low` holds the exploratory LoRA runs at
    the lower rate (three seeds); they are drawn as a fifth series when present."""
    scales = [s for s in SCALES if ((df['model_key'] == s[0]) & (df['rank'] == 16)).any()]
    if not scales:
        return None
    series = [(m, df) for m in METHODS]
    if low is not None and not low.empty:
        series.append((LOW_RATE, low))
    rows, y, seps = [], 0.0, []
    for g, group in enumerate(F1_GROUPS):
        if g:
            seps.append(y - 0.5 + 0.15)
            y += 0.3
        for metric, label in group:
            rows.append((metric, label, y))
            y += 1.0
    fig, axes = plt.subplots(1, len(scales), figsize=(COLUMN, 2.75), sharey=True, squeeze=False)
    step = 0.17
    for ax, (key, label) in zip(axes[0], scales):
        for j, ((method, mlabel, colour, marker, filled), frame) in enumerate(series):
            sub = frame[(frame['model_key'] == key) & (frame['rank'] == 16) & (frame['method'] == method)]
            sub = sub.set_index('metric')
            xs, ys, lo, hi = [], [], [], []
            for metric, _, y0 in rows:
                if metric in sub.index:
                    r = sub.loc[metric]
                    xs.append(r['delta'])
                    ys.append(y0 + (j - (len(series) - 1) / 2) * step)
                    lo.append(r['delta'] - r['ci_low'])
                    hi.append(r['ci_high'] - r['delta'])
            if xs:
                ax.errorbar(xs, ys, xerr=[lo, hi], fmt=marker, ms=3.2, color=colour, ecolor=colour,
                            elinewidth=0.7, capsize=0, mec=colour, mew=0.8,
                            mfc=colour if filled else 'white', label=mlabel, zorder=3)
        ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
        for sy in seps:
            ax.axhline(sy, color=MUTED, lw=0.4, zorder=1)
        ax.set_xscale('symlog', linthresh=LINTHRESH, linscale=0.7)
        ax.set_xlim(-90, 60)
        ax.set_xticks([-50, -5, 0, 5, 50])
        ax.set_xticklabels(['−50', '−5', '0', '5', '50'])
        ax.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator([-20, -10, -2, 2, 10, 20]))
        ax.grid(True, axis='x', which='major', color=GRID, lw=0.5)
        ax.grid(False, axis='y')
        ax.tick_params(axis='y', length=0)
        ax.tick_params(axis='x', which='minor', length=1.5, width=0.4)
        ax.set_title(label, fontsize=7, color=TEXT, pad=2)
        for y0 in [r[2] for r in rows][::2]:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color='#f5f5f5', lw=0, zorder=0)
    axes[0, 0].set_yticks([r[2] for r in rows])
    axes[0, 0].set_yticklabels([r[1] for r in rows])
    axes[0, 0].set_ylim(rows[-1][2] + 0.55, -0.55)
    fig.supxlabel('Change against the untuned model (points)', fontsize=7, color=TEXT, x=0.615, y=0.005)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles = [h[0] for h in handles]  # marker only: the legend names series, the caption explains the bars
    fig.legend(handles[:4], labels[:4], loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.005),
               handletextpad=0.2, columnspacing=1.2, borderpad=0)
    if len(handles) > 4:
        fig.legend(handles[4:], labels[4:], loc='upper center', ncol=1, bbox_to_anchor=(0.5, 0.955),
                   handletextpad=0.2, borderpad=0)
    fig.subplots_adjust(left=0.245, right=0.985, top=0.855 if len(handles) > 4 else 0.9, bottom=0.115, wspace=0.17)
    path = out / 'F1_change_vs_untuned.png'
    fig.savefig(path)
    plt.close(fig)
    return path


def f2(df: pd.DataFrame, out: Path) -> Path | None:
    lora = df[df['method'] == 'lora']
    scales = [s for s in SCALES[:2] if (lora['model_key'] == s[0]).any() and lora[lora['model_key'] == s[0]]['rank'].nunique() > 1]
    if not scales:
        return None
    fig, axes = plt.subplots(1, len(scales), figsize=(COLUMN, 1.9), sharey=True, squeeze=False)
    for ax, (key, label) in zip(axes[0], scales):
        sub = lora[lora['model_key'] == key]
        for metric, mlabel, colour, marker, ls in F2_METRICS:
            rows = sub[sub['metric'] == metric].sort_values('rank')
            if rows.empty:
                continue
            ax.errorbar(rows['rank'], rows['delta'], yerr=[rows['delta'] - rows['ci_low'], rows['ci_high'] - rows['delta']],
                        fmt=marker, ls=ls, ms=3.5, lw=1.0, color=colour, elinewidth=0.7, capsize=0,
                        mec=colour, mew=0.8, mfc='white', label=mlabel)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xscale('log', base=2)
        ax.set_xlim(3, 85)
        ax.set_xticks([4, 16, 64])
        ax.set_xticklabels(['4', '16', '64'])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel('LoRA rank', labelpad=1)
        ax.set_title(label, fontsize=7, color=TEXT, pad=2)
    axes[0, 0].set_ylabel('Change (points)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.56, 1.01), handletextpad=0.4,
               columnspacing=1.5, handlelength=2.6, borderpad=0, labelspacing=0.25)
    fig.subplots_adjust(left=0.15, right=0.985, top=0.76, bottom=0.17, wspace=0.08)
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
    full = df[df['seeds'] == 3]
    df = full[(full['lr'] - full['method'].map(chosen)).abs() < 1e-12]
    low = full[(full['method'] == 'lora') & ((full['lr'] - 5e-4).abs() < 1e-12)]  # exploratory, three seeds
    style()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path in (('F1', f1(df, args.out, low)), ('F2', f2(df, args.out))):
        print(f'{name}: {path or "no data yet"}')


if __name__ == '__main__':
    main()

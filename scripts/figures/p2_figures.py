#!/usr/bin/env python3
"""Paper 2 figure from results/summary/p2_contrasts.csv (written by scripts/p2_compare.py).

F3: change against cell T per metric (difference of seed means, paired-bootstrap 95% CI), one panel per
    size, one marker per cell: T+R, N, N+R and, when its contrasts exist, the exploratory T_S.
Every point comes from p2_contrasts.csv; a missing contrast is a missing point, never an estimate.
PNG at 300 dpi, two columns (7.16 in).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import GRID, MUTED, TEXT, style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VAULT_ASSETS = Path.home() / 'Notes' / 'Thesis' / 'Assets' / 'Paper 2'
# shape and fill keep cells apart in grayscale; colour is the redundant encoding (palette slots 1-4)
CELLS = [('T+R - T', 'T+R', '#257de0', 'o', True), ('N - T', 'N', '#f47230', 's', False),
         ('N+R - T', 'N+R', '#00b894', '^', True), ('T_S - T', 'T_S (exploratory)', '#b07800', 'D', False)]
METRICS = [('kazmmlu_acc', 'KazMMLU'), ('belebele_kk_acc', 'Belebele kk'), ('belebele_ru_acc', 'Belebele ru'),
           ('belebele_en_acc', 'Belebele en'), ('flores_en_kk_chrfpp', 'FLORES+ en→kk'),
           ('flores_kk_en_chrfpp', 'FLORES+ kk→en'), ('fidelity_kaz', 'Kazakh fidelity'), ('lcb_lpr', 'LCB LPR ru/en')]
SIZES = [('0.6b', 'Qwen3-0.6B'), ('1.7b', 'Qwen3-1.7B')]


def f3(df: pd.DataFrame, out: Path) -> Path | None:
    cells = [c for c in CELLS if (df['contrast'] == c[0]).any()]
    metrics = [m for m in METRICS if (df['metric'] == m[0]).any()]
    if not cells or not metrics:
        return None
    fig, axes = plt.subplots(len(SIZES), 1, figsize=(7.16, 1.8 * len(SIZES) + 0.5), sharex=True)
    width = 0.8 / len(cells)
    for ax, (size, label) in zip(axes, SIZES):
        for j, (contrast, clabel, colour, marker, filled) in enumerate(cells):
            xs, ys, lo, hi = [], [], [], []
            for i, (metric, _) in enumerate(metrics):
                row = df[(df['size'] == size) & (df['contrast'] == contrast) & (df['metric'] == metric)]
                if row.empty:
                    continue
                r = row.iloc[0]
                xs.append(i - 0.4 + width * (j + 0.5)); ys.append(r['value'])
                lo.append(r['value'] - r['ci_low']); hi.append(r['ci_high'] - r['value'])
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=marker, ms=4, color=colour, ecolor=colour, elinewidth=0.8,
                        capsize=0, mfc=colour if filled else 'white', label=clabel if size == SIZES[0][0] else None)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.axvline(3.5, color=GRID, lw=0.8)
        ax.set_ylabel('Change vs T\n(points)')
        ax.set_title(label, loc='left', fontsize=8, color=TEXT)
    axes[-1].set_xticks(range(len(metrics)), [m[1] for m in metrics], rotation=30, ha='right')
    fig.legend(loc='upper center', ncol=len(cells), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'F3_cells_vs_T.png'
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--contrasts', type=Path, default=ROOT / 'results' / 'summary' / 'p2_contrasts.csv')
    parser.add_argument('--out', type=Path, default=VAULT_ASSETS)
    args = parser.parse_args()
    if not args.contrasts.exists():
        sys.exit(f'{args.contrasts} not found: run scripts/p2_compare.py first')
    style()
    print('F3:', f3(pd.read_csv(args.contrasts), args.out) or 'no data yet')


if __name__ == '__main__':
    main()

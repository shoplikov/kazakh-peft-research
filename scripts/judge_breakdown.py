"""Paper 2, exploratory: break the pairwise judge results down (review 2026-12-05, items M3 and M4).

For every `results/judge/<name>.json` comparison with its `.judgments.jsonl`, and the two cells' native
predictions, report the B-side win rate (ties and unparsed count half, as registered) overall and in subsets:
- decisive verdicts only (ties and unparsed dropped);
- by prompt source (FineWeb-2 test passages vs primeminister.kz pages);
- pairs where neither answer loops, and pairs where both loop (`metrics.degenerate_loop`);
- by answer-length ratio B/A in words (B shorter < 0.8, similar 0.8-1.25, B longer > 1.25).
Each subset win rate has a 95% CI from a bootstrap over prompts (the same resampled prompts for every
seed pair, 1,000 resamples, seed 20261031, as in judge.py). Nothing here changes the registered P6 test.

Usage: python -I scripts/judge_breakdown.py [--names 0.6b_n_vs_T,...] [--out results/judge/breakdown.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts' / 'eval'))
from metrics import degenerate_loop  # noqa: E402

N_BOOT, BOOT_SEED = 1000, 20261031
SOURCES = {'fineweb-test': 'fineweb', 'crawl-primeminister': 'gov'}


def read_jsonl(p: Path) -> list[dict]:
    with open(p, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def masked_win(score: np.ndarray, mask: np.ndarray, n: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """score, mask: run pairs x items. Mean of score over masked cells, CI from resampling items (columns)."""
    k = int(mask.sum())
    if k == 0:
        return {'n': 0, 'win': float('nan'), 'lo': float('nan'), 'hi': float('nan')}
    point = float((score * mask).sum() / k)
    rng = np.random.default_rng(seed)
    m = score.shape[1]
    boots = []
    for _ in range(n):
        cols = rng.integers(0, m, m)
        mk = mask[:, cols]
        s = mk.sum()
        if s:
            boots.append((score[:, cols] * mk).sum() / s)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {'n': k, 'win': point, 'lo': float(lo), 'hi': float(hi)}


def source_of(item_id: str) -> str:
    for prefix, name in SOURCES.items():
        if item_id.startswith('gen-' + prefix):
            return name
    return 'other'


def breakdown(name: str, results: Path) -> list[dict]:
    rows = read_jsonl(results / 'judge' / f'{name}.judgments.jsonl')
    pairs = sorted({r['pair'] for r in rows})
    ids = sorted({r['id'] for r in rows})
    col = {i: n for n, i in enumerate(ids)}
    preds = {}
    for r in rows:
        for rid in (r['run_a'], r['run_b']):
            if rid not in preds:
                preds[rid] = {p['id']: p for p in read_jsonl(results / rid / 'predictions' / 'native.jsonl')}
    shape = (len(pairs), len(ids))
    score = np.full(shape, np.nan)
    loop_a, loop_b = np.zeros(shape), np.zeros(shape)
    len_a, len_b = np.zeros(shape), np.zeros(shape)
    for r in rows:
        k, j = r['pair'], col[r['id']]
        score[k, j] = r['score_b']
        pa, pb = preds[r['run_a']][r['id']], preds[r['run_b']][r['id']]
        loop_a[k, j] = degenerate_loop(pa['hyp'], pa['finished'])
        loop_b[k, j] = degenerate_loop(pb['hyp'], pb['finished'])
        len_a[k, j] = len(pa['hyp'].split())
        len_b[k, j] = len(pb['hyp'].split())
    assert not np.isnan(score).any(), f'{name}: missing judgments'
    ratio = (len_b + 1) / (len_a + 1)
    src = np.array([[source_of(i) for i in ids]] * len(pairs))
    ones = np.ones(shape, dtype=bool)
    subsets = {
        'all': ones,
        'decisive': score != 0.5,
        'source=fineweb': src == 'fineweb',
        'source=gov': src == 'gov',
        'neither_loops': (loop_a == 0) & (loop_b == 0),
        'neither_loops_decisive': (loop_a == 0) & (loop_b == 0) & (score != 0.5),
        'both_loop': (loop_a == 1) & (loop_b == 1),
        'len_B_shorter': ratio < 0.8,
        'len_similar': (ratio >= 0.8) & (ratio <= 1.25),
        'len_B_longer': ratio > 1.25,
    }
    out = []
    for sub, mask in subsets.items():
        res = masked_win(score, mask.astype(float))
        tie = float(((score == 0.5) & mask).sum() / mask.sum()) if mask.sum() else float('nan')
        out.append({'comparison': name, 'subset': sub, 'n_judgments': res['n'],
                    'share_of_all': round(res['n'] / score.size, 4), 'win_rate_b': round(res['win'], 4),
                    'ci_low': round(res['lo'], 4), 'ci_high': round(res['hi'], 4), 'tie_share': round(tie, 4)})
    out.append({'comparison': name, 'subset': 'descriptives', 'n_judgments': int(score.size),
                'share_of_all': 1.0, 'win_rate_b': '', 'ci_low': '', 'ci_high': '', 'tie_share': '',
                'median_words_a': float(np.median(len_a)), 'median_words_b': float(np.median(len_b)),
                'loop_rate_a': round(float(loop_a.mean()), 4), 'loop_rate_b': round(float(loop_b.mean()), 4)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', type=Path, default=ROOT / 'results')
    ap.add_argument('--names', default='', help='comma-separated comparison names; default: every judge JSON')
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args()
    names = a.names.split(',') if a.names else sorted(
        p.stem for p in (a.results / 'judge').glob('*.json') if (a.results / 'judge' / f'{p.stem}.judgments.jsonl').exists())
    rows = [r for n in names for r in breakdown(n, a.results)]
    fields = ['comparison', 'subset', 'n_judgments', 'share_of_all', 'win_rate_b', 'ci_low', 'ci_high', 'tie_share',
              'median_words_a', 'median_words_b', 'loop_rate_a', 'loop_rate_b']
    out = a.out or a.results / 'judge' / 'breakdown.csv'
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r['subset'] == 'descriptives':
            print(f"{r['comparison']:16s} words A/B {r['median_words_a']:.0f}/{r['median_words_b']:.0f}  "
                  f"loop A/B {r['loop_rate_a']:.3f}/{r['loop_rate_b']:.3f}")
        else:
            print(f"{r['comparison']:16s} {r['subset']:24s} n={r['n_judgments']:4d} win={r['win_rate_b']:.3f} "
                  f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] ties={r['tie_share']:.2f}")
    print('wrote', out)


if __name__ == '__main__':
    main()

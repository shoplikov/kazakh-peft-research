#!/usr/bin/env python3
"""Descriptive tables for the human check of the judge (vault: 4 Experiments/P2-J1, Decision Log 2026-12-07).

Reads data/p2/rating/human/{pairs_human,train_human}.jsonl, the keys in data/p2/rating and the judge's verdicts
on the same pairs (results/judge/rating_pairs.jsonl). Writes results/judge/human_check.json:
  agreement   the registered test (judge.agreement), unchanged, plus a Wilson 95% interval of the share
  confusion   reviewed mark x judge verdict, counts over the 60 pairs
  preference  which cell each rater prefers (N, T or tie), all pairs and by size; decisive share for N
  train       reviewed mark (1-3) against the judge's pointwise score (2-5): counts, mean per score, Spearman rho

  python -I scripts/judge_human_check.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'eval'))
import judge  # noqa: E402

RATING = ROOT / 'data' / 'p2' / 'rating'


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx, syy = sum((a - mx) ** 2 for a in x), sum((b - my) ** 2 for b in y)
    return sxy / (sxx * syy) ** 0.5


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    """Wilson score interval (95%) for a share k / n."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [c - h, c + h]


def prefers(label: str, n_is: str) -> str:
    return 'tie' if label == 'tie' else ('N' if label == n_is else 'T')


def pref_table(labels: dict[str, str], key: dict[str, dict], ids: list[str]) -> dict:
    c = Counter(prefers(labels[i], key[i]['n_is']) for i in ids)
    dec = c['N'] + c['T']
    return {'pairs': len(ids), 'N': c['N'], 'T': c['T'], 'tie': c['tie'],
            'n_share_decisive': c['N'] / dec if dec else None,
            'n_win_rate_ties_half': (c['N'] + 0.5 * c['tie']) / len(ids)}


def main() -> None:
    human = {r['id']: r['label'] for r in read_jsonl(RATING / 'human' / 'pairs_human.jsonl')}
    jud = {r['id']: r['label'] for r in read_jsonl(ROOT / 'results' / 'judge' / 'rating_pairs.jsonl')}
    key = {r['id']: r for r in read_jsonl(RATING / 'pairs_key.jsonl')}
    ids = sorted(key)
    assert set(human) == set(jud) == set(ids), 'pair ids differ'
    conf = Counter((human[i], jud[i]) for i in ids)
    labels = ('a', 'b', 'tie')
    agr = judge.agreement(human, jud)
    agr['agreement_wilson95'] = wilson(agr['agree'], agr['human_non_tie'])
    out = {'agreement': agr,
           'confusion_reviewed_by_judge': {h: {j: conf[(h, j)] for j in labels} for h in labels},
           'opposite_verdicts': sum(conf[(h, j)] for h, j in (('a', 'b'), ('b', 'a'))),
           'preference': {}}
    for name, sub in (('all', ids), ('0.6b', [i for i in ids if key[i]['size'] == '0.6b']),
                      ('1.7b', [i for i in ids if key[i]['size'] == '1.7b'])):
        out['preference'][name] = {'reviewed': pref_table(human, key, sub), 'judge': pref_table(jud, key, sub)}
    th = {r['id']: r['score'] for r in read_jsonl(RATING / 'human' / 'train_human.jsonl')}
    tk = {r['id']: r['judge_score'] for r in read_jsonl(RATING / 'train_key.jsonl')}
    tids = sorted(tk)
    assert set(th) == set(tids), 'training ids differ'
    cross = Counter((tk[i], th[i]) for i in tids)
    out['train'] = {
        'items': len(tids),
        'counts_judge_score_by_reviewed_mark': {str(j): {str(h): cross[(j, h)] for h in (1, 2, 3)}
                                                for j in sorted(set(tk.values()))},
        'mean_reviewed_mark_by_judge_score': {str(j): sum(th[i] for i in tids if tk[i] == j) /
                                              sum(tk[i] == j for i in tids) for j in sorted(set(tk.values()))},
        'spearman_rho': pearson(ranks([tk[i] for i in tids]), ranks([th[i] for i in tids])),
        'kept_by_filter_marked_1': sum(tk[i] >= 4 and th[i] == 1 for i in tids),
        'kept_by_filter': sum(tk[i] >= 4 for i in tids),
        'dropped_by_filter_marked_3': sum(tk[i] < 4 and th[i] == 3 for i in tids),
        'dropped_by_filter': sum(tk[i] < 4 for i in tids)}
    path = ROOT / 'results' / 'judge' / 'human_check.json'
    path.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

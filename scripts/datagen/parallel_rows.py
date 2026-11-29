#!/usr/bin/env python3
"""Paper 2: translation rows from aligned kk/ru/en pages of a crawl (Decision Log 2026-11-29 "Paper 2 native
sources": parallel pairs enter N only in the directions with Kazakh output, en->kk and ru->kk).

Input: data/raw/crawl/<site>/aligned.jsonl from `crawl_domain.py align` ({"id", "kk": {...}, "ru"?, "en"?},
each {"url", "title", "text"}). Paragraphs are aligned by length with a Gale-Church-style dynamic program
(Gale & Church 1993: beads 1:1, 1:2, 2:1, 1:0, 0:1 with their prior costs; match cost -log P(|delta|),
delta = (len_kk - MU*len_src) / sqrt(S2 * len_src)). Then:
  skip         an unmatched paragraph (footer, caption) breaks the segment
  ratio        a bead whose Kazakh/source length ratio is outside RATIO[src] breaks the segment
  merge_part   in a 1:2 / 2:1 bead a part is shorter than MIN_MERGE_PART of the single side (stray caption)
  numbers      the multiset of digit groups differs between the two sides (misalignment guard)
  src_langid   the source side is not in the source language (GlotLID)
Consecutive good beads are merged into segments of MIN_CHARS..MAX_CHARS source characters.
Each segment becomes one row; the instruction is drawn (seeded) from TEMPLATES, which differ from the
FLORES+ evaluation template (scripts/eval/gen.py TRANSLATE) in wording. filter.py runs afterwards
(Kazakh output langid, analyzer, dedup, contamination).
Writes data/p2/pools/parallel_raw.jsonl and parallel_raw.manifest.json (counts only).
Usage: python -I scripts/datagen/parallel_rows.py data/raw/crawl/primeminister/aligned.jsonl [...]
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from common import DATA, read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402

SEED = 20261129
MIN_CHARS, MAX_CHARS = 150, 1500
RATIO = {'ru': (0.6, 1.6), 'en': (0.8, 2.0)}  # len(kk) / len(source), per paragraph
MU = {'ru': 1.0, 'en': 1.2}  # expected len(kk) / len(source)
MIN_MERGE_PART = 0.30
S2 = 6.8  # Gale & Church variance per character
BEAD_COST = {(1, 1): 0.12, (1, 2): 2.42, (2, 1): 2.42, (1, 0): 4.61, (0, 1): 4.61}  # -ln of their bead priors
GLOT = {'ru': 'rus_Cyrl', 'en': 'eng_Latn'}
TEMPLATES = {  # instruction only; the source text goes into "input"
    'en': ['Мына ағылшынша мәтінді қазақ тіліне аударыңыз.',
           'Төмендегі мәтіннің қазақша аудармасын жазыңыз.',
           'Осы абзацты ағылшын тілінен қазақ тіліне аударып беріңізші.',
           'Please render this passage in Kazakh.',
           'Give a Kazakh version of the text below.',
           'Переведите этот английский текст на казахский язык.'],
    'ru': ['Мына орысша мәтінді қазақ тіліне аударыңыз.',
           'Төмендегі мәтіннің қазақша аудармасын жазыңыз.',
           'Осы абзацты орыс тілінен қазақ тіліне аударып беріңізші.',
           'Переведите текст ниже на казахский язык.',
           'Сделайте казахский перевод этого фрагмента.',
           'Please render this Russian passage in Kazakh.'],
}


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r'\n+', text or '') if p.strip()]


def align_paragraphs(pk: list[str], ps: list[str], mu: float) -> list[tuple[list[str], list[str]]]:
    """Minimum-cost bead sequence over the two paragraph lists (lengths only)."""
    import math
    INF = float('inf')
    n, m = len(pk), len(ps)
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if cost[i][j] == INF:
                continue
            for (di, dj), pen in BEAD_COST.items():
                ii, jj = i + di, j + dj
                if ii > n or jj > m:
                    continue
                c = pen
                if di and dj:
                    lk = sum(len(x) for x in pk[i:ii]) + 1
                    ls = sum(len(x) for x in ps[j:jj]) + 1
                    delta = abs(lk - mu * ls) / math.sqrt(S2 * ls)
                    c += -math.log(max(1e-12, math.erfc(delta / math.sqrt(2))))  # 2 * (1 - Phi(delta))
                if cost[i][j] + c < cost[ii][jj]:
                    cost[ii][jj] = cost[i][j] + c
                    back[ii][jj] = (i, j)
    beads, i, j = [], n, m
    while (i, j) != (0, 0):
        pi, pj = back[i][j]
        beads.append((pk[pi:i], ps[pj:j]))
        i, j = pi, pj
    return beads[::-1]


def segments(kk: str, src: str, lang: str, langid=None, reasons: Counter | None = None) -> list[tuple[str, str]]:
    """Aligned (kk, source) segments of one page pair."""
    reasons = reasons if reasons is not None else Counter()
    pk, ps = paragraphs(kk), paragraphs(src)
    if not pk or not ps:
        return []
    lo, hi = RATIO[lang]
    out, cur_k, cur_s = [], [], []

    def flush():
        s = '\n'.join(cur_s)
        if MIN_CHARS <= len(s) <= MAX_CHARS:
            out.append(('\n'.join(cur_k), s))
        elif cur_s:
            reasons['seg_length'] += 1
        cur_k.clear()
        cur_s.clear()

    for bk, bs in align_paragraphs(pk, ps, MU[lang]):
        k, s = '\n'.join(bk), '\n'.join(bs)
        bad = None
        if not bk or not bs:
            bad = 'skip'
        elif not lo <= len(k) / len(s) <= hi:
            bad = 'ratio'
        elif len(bk) + len(bs) == 3 and min(map(len, bk + bs)) < MIN_MERGE_PART * max(map(len, bk + bs)):
            bad = 'merge_part'
        elif sorted(re.findall(r'\d+', k)) != sorted(re.findall(r'\d+', s)):
            bad = 'numbers'
        elif langid is not None and langid(s) != GLOT[lang]:
            bad = 'src_langid'
        if bad:
            reasons[bad] += 1
            flush()
            continue
        if len('\n'.join(cur_s + [s])) > MAX_CHARS:
            flush()
        cur_k.append(k)
        cur_s.append(s)
    flush()
    return out


def build(groups: list[dict], langid=None, seed: int = SEED) -> tuple[list[dict], Counter]:
    rng = random.Random(seed)
    rows, reasons = [], Counter()
    for g in sorted(groups, key=lambda g: g['id']):
        for lang in ('en', 'ru'):
            if lang not in g:
                continue
            reasons[f'pairs_{lang}'] += 1
            for i, (k, s) in enumerate(segments(g['kk']['text'], g[lang]['text'], lang, langid, reasons)):
                rows.append({'id': f"par-{g['id']}-{lang}-{i}", 'instruction': rng.choice(TEMPLATES[lang]),
                             'input': s, 'output': k, 'lang': 'kk', 'source': 'parallel', 'task': f'translate_{lang}_kk',
                             'url': g['kk']['url']})
    reasons['rows'] = len(rows)
    return rows, reasons


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('aligned', type=Path, nargs='+')
    a = ap.parse_args()
    from metrics import glotlid_label
    groups = [g for p in a.aligned for g in read_jsonl(p)]
    rows, reasons = build(groups, glotlid_label)
    out = DATA / 'p2' / 'pools' / 'parallel_raw.jsonl'
    write_jsonl(out, rows)
    write_json(out.with_name('parallel_raw.manifest.json'), {
        'inputs': {str(p): sha256_file(p) for p in a.aligned}, 'groups': len(groups), 'seed': SEED,
        'chars': [MIN_CHARS, MAX_CHARS], 'ratio': RATIO, 'templates': TEMPLATES, 'reasons': dict(reasons),
        'rows_by_task': dict(Counter(r['task'] for r in rows)), 'output_sha256': sha256_file(out)})
    print(dict(reasons))


if __name__ == '__main__':
    main()

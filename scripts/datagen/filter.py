#!/usr/bin/env python3
"""Paper 2: filter a candidate instruction pool (generated, parallel or replay rows) before mixing.

Row format: {"id", "instruction", "input", "output", "lang", "source", "task"}; `lang` is the expected
language of the output (kk, ru or en). Checks, in order (the first failure is the reason recorded):
  empty        instruction or output empty
  length       output shorter than MIN_CHARS or longer than MAX_CHARS characters
  loop         output repeats a word 4-gram at least 4 times (metrics.degenerate_loop, finished=False)
  langid       GlotLID label of the output is not the expected language
  analyzer     kk output: share of Cyrillic words accepted by Apertium-kaz below MIN_ACCEPT
  exact_dup    identical (instruction, input, output) after normalization
  near_dup     MinHash near duplicate of the user turn (prepare_data.near_dedup)
  contaminated any word 13-gram shared with an evaluation set (overlap_check.eval_sets)
Writes the kept rows and a report with counts per reason (never text).
Usage: python -I scripts/datagen/filter.py IN.jsonl OUT.jsonl [--no-contamination]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from common import read_jsonl, sha256_file, user_turn, write_json, write_jsonl  # noqa: E402

GLOT = {'kk': 'kaz_Cyrl', 'ru': 'rus_Cyrl', 'en': 'eng_Latn'}
MIN_CHARS, MAX_CHARS = 20, 6000
MIN_ACCEPT = 0.80


def row_reason(row: dict, langid, accept_share) -> str | None:
    """Per-row checks; langid(text)->GlotLID label, accept_share(text)->float or None (no Cyrillic words)."""
    from metrics import degenerate_loop
    out = (row.get('output') or '').strip()
    if not (row.get('instruction') or '').strip() or not out:
        return 'empty'
    if not MIN_CHARS <= len(out) <= MAX_CHARS:
        return 'length'
    if degenerate_loop(out, finished=False):
        return 'loop'
    lang = row.get('lang', 'kk')
    if langid(out) != GLOT[lang]:
        return 'langid'
    if lang == 'kk':
        share = accept_share(out)
        if share is None or share < MIN_ACCEPT:
            return 'analyzer'
    return None


def filter_rows(rows: list[dict], langid, accept_share, eval_grams: set | None) -> tuple[list[dict], Counter]:
    from overlap_check import ngrams
    from prepare_data import exact_dedup, near_dedup
    reasons, kept = Counter(), []
    for row in rows:
        r = row_reason(row, langid, accept_share)
        if r:
            reasons[r] += 1
        else:
            kept.append(row)
    kept, n = exact_dedup(kept)
    reasons['exact_dup'] += n
    kept, n = near_dedup(kept)
    reasons['near_dup'] += n
    if eval_grams is not None:
        clean = []
        for row in kept:
            if (ngrams(user_turn(row)) | ngrams(row['output'])) & eval_grams:
                reasons['contaminated'] += 1
            else:
                clean.append(row)
        kept = clean
    return kept, reasons


def _accept_share(text: str) -> float | None:
    from metrics import apertium_counts
    ok, total = apertium_counts(text)
    return ok / total if total else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('inp', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--no-contamination', action='store_true', help='smoke tests only')
    a = ap.parse_args()
    from metrics import glotlid_label
    rows = read_jsonl(a.inp)
    grams = None
    if not a.no_contamination:
        from overlap_check import eval_sets, ngrams
        grams = set()
        for items in eval_sets().values():
            for _, text in items:
                grams |= ngrams(text)
    kept, reasons = filter_rows(rows, glotlid_label, _accept_share, grams)
    write_jsonl(a.out, kept)
    report = {'input': str(a.inp), 'input_sha256': sha256_file(a.inp), 'rows_in': len(rows), 'rows_kept': len(kept),
              'dropped': dict(reasons), 'kept_by_lang': dict(Counter(r.get('lang', 'kk') for r in kept)),
              'kept_by_task': dict(Counter(r.get('task', '') for r in kept)),
              'thresholds': {'min_chars': MIN_CHARS, 'max_chars': MAX_CHARS, 'min_accept': MIN_ACCEPT},
              'contamination_checked': grams is not None, 'output_sha256': sha256_file(a.out)}
    write_json(a.out.with_suffix('.filter.json'), report)
    print(report)


if __name__ == '__main__':
    main()

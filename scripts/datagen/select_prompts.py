#!/usr/bin/env python3
"""Paper 2: select the native prompt set (Decision Log 2026-11-29 "Paper 2 native passages", prompt-set rule).

Input: the `generate.py --prompts-only` output on data/raw/native/promptsrc.jsonl (FineWeb-2 test passages and
held-out crawl passages). A prompt is valid if it passes, in order (first failure is the reason):
  empty         instruction empty
  length        instruction shorter than MIN_CHARS or longer than MAX_CHARS characters
  refers_text   instruction points at a text the student never sees ("мәтін", "үзінді", "жоғарыда" ...);
                qa/explain prompts must stand alone
  langid        GlotLID label of the instruction is not kaz_Cyrl
  analyzer      share of Cyrillic words accepted by Apertium-kaz below MIN_ACCEPT (same gate as filter.py)
  exact_dup     identical after normalization to an earlier valid prompt
  contaminated  shares a word 13-gram with an evaluation set (overlap_check.eval_sets, without the native_* sets:
                those are this prompt set and its own source passages, which a grounded prompt may quote)
Rule: every valid crawl prompt is kept; the set is filled to N_TARGET by a seeded draw from the valid
FineWeb-test prompts (both lists sorted by id first). If valid crawl prompts alone exceed N_TARGET, a seeded
draw of N_TARGET of them is taken.
Writes data/eval/native_prompts.jsonl ({"id", "instruction", "source", "task", "passage_id", "url"}) and
native_prompts.manifest.json (counts per reason and sha256; never text). data/eval/ is git-ignored.
Usage: python -I scripts/datagen/select_prompts.py data/raw/gen/prompts.jsonl data/raw/native/promptsrc.jsonl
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
from common import EVAL, normalize_text, read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402

SEED = 20261129
N_TARGET = 300
MIN_CHARS, MAX_CHARS = 15, 500
MIN_ACCEPT = 0.80
REFERS = re.compile(r'(мәтін|үзінді|жоғарыда|төменде|берілген|аталған мақала|мақалада|мақаланың)', re.I)


def prompt_reason(instr: str, langid, accept_share) -> str | None:
    instr = (instr or '').strip()
    if not instr:
        return 'empty'
    if not MIN_CHARS <= len(instr) <= MAX_CHARS:
        return 'length'
    if REFERS.search(instr):
        return 'refers_text'
    if langid(instr) != 'kaz_Cyrl':
        return 'langid'
    share = accept_share(instr)
    if share is None or share < MIN_ACCEPT:
        return 'analyzer'
    return None


def select(rows: list[dict], langid, accept_share, eval_grams: set | None, n: int = N_TARGET,
           seed: int = SEED) -> tuple[list[dict], Counter]:
    from overlap_check import ngrams
    reasons, valid, seen = Counter(), [], set()
    for r in sorted(rows, key=lambda r: r['id']):
        why = prompt_reason(r.get('instruction', ''), langid, accept_share)
        key = normalize_text(r.get('instruction', ''))
        if why is None and key in seen:
            why = 'exact_dup'
        if why is None and eval_grams and ngrams(r['instruction']) & eval_grams:
            why = 'contaminated'
        if why:
            reasons[f"{r['source']}:{why}"] += 1
            continue
        seen.add(key)
        valid.append(r)
    crawl = [r for r in valid if r['source'].startswith('crawl')]
    web = [r for r in valid if not r['source'].startswith('crawl')]
    rng = random.Random(seed)
    if len(crawl) >= n:
        chosen = rng.sample(crawl, n)
    else:
        chosen = crawl + rng.sample(web, min(n - len(crawl), len(web)))
    reasons.update({'valid_crawl': len(crawl), 'valid_web': len(web), 'chosen': len(chosen),
                    'chosen_crawl': sum(r['source'].startswith('crawl') for r in chosen)})
    return sorted(chosen, key=lambda r: r['id']), reasons


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('prompts', type=Path)
    ap.add_argument('passages', type=Path)
    a = ap.parse_args()
    from metrics import apertium_counts, glotlid_label
    from overlap_check import eval_sets, ngrams

    def accept_share(text):
        ok, total = apertium_counts(text)
        return ok / total if total else None

    grams = set()
    for name, items in eval_sets().items():
        if name.startswith('native_'):
            continue
        for _, t in items:
            grams |= ngrams(t)
    urls = {p['id']: p.get('url', '') for p in read_jsonl(a.passages)}
    chosen, reasons = select(read_jsonl(a.prompts), glotlid_label, accept_share, grams)
    out_rows = [{'id': r['id'], 'instruction': r['instruction'], 'source': r['source'], 'task': r['task'],
                 'passage_id': r['passage_id'], 'url': urls.get(r['passage_id'], '')} for r in chosen]
    out = EVAL / 'native_prompts.jsonl'
    write_jsonl(out, out_rows)
    write_json(out.with_name('native_prompts.manifest.json'), {
        'prompts': str(a.prompts), 'prompts_sha256': sha256_file(a.prompts), 'passages_sha256': sha256_file(a.passages),
        'seed': SEED, 'n_target': N_TARGET, 'chars': [MIN_CHARS, MAX_CHARS], 'min_accept': MIN_ACCEPT,
        'refers_pattern': REFERS.pattern, 'contamination_sets': 'overlap_check.eval_sets minus native_*', 'reasons': dict(reasons),
        'tasks': dict(Counter(r['task'] for r in out_rows)), 'output_sha256': sha256_file(out)})
    print(dict(reasons))


if __name__ == '__main__':
    main()

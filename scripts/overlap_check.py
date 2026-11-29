#!/usr/bin/env python3
"""Work item 2: 13-gram overlap between the training subset and every evaluation set (counts only).

Text is normalized (NFC, whitespace, case fold), punctuation is stripped and split on whitespace.
An evaluation item is flagged when any of its word 13-grams also occurs in the training subset
(user turn + answer). Items shorter than 13 words cannot be flagged; their number is reported.
Writes results/contamination/overlap.json with counts and flagged item IDs, never text.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL, PROCESSED, RESULTS, normalize_text, read_jsonl, user_turn, write_json  # noqa: E402

N = 13
_PUNCT = re.compile(r'[^\w\s]', re.UNICODE)


def words(text: str) -> list[str]:
    return _PUNCT.sub(' ', normalize_text(text)).split()


def ngrams(text: str, n: int = N) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def train_ngrams(rows: list[dict]) -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    for row in rows:
        grams |= ngrams(user_turn(row))
        grams |= ngrams(row['output'])
    return grams


def check(items: list[tuple[str, str]], grams: set) -> dict:
    flagged, short = [], 0
    for item_id, text in items:
        g = ngrams(text)
        if not g:
            short += 1
        elif g & grams:
            flagged.append(item_id)
    return {'items': len(items), 'flagged': len(flagged), 'too_short_to_check': short,
            'flagged_ids': flagged[:200]}


def eval_sets() -> dict[str, list[tuple[str, str]]]:
    sets = {}
    mmlu = read_jsonl(EVAL / 'kazmmlu_kk.jsonl')
    sets['kazmmlu_kk'] = [(r['id'], r['question'] + ' ' + ' '.join(r['options'])) for r in mmlu]
    for lang in ('kaz_Cyrl', 'rus_Cyrl', 'eng_Latn'):
        rows = read_jsonl(EVAL / 'flores' / f'devtest.{lang}.jsonl')
        sets[f'flores_devtest_{lang}'] = [(str(r['id']), r['text']) for r in rows]
    from datasets import load_dataset
    from fetch_eval import BELEBELE
    for lang in ('kaz_Cyrl', 'rus_Cyrl', 'eng_Latn'):
        ds = load_dataset(BELEBELE[0], lang, split='test', revision=BELEBELE[1])
        passages = {}
        for r in ds:
            passages.setdefault(r['link'], r['flores_passage'])
        sets[f'belebele_{lang}_questions'] = [
            (f"{r['link']}#{r['question_number']}",
             ' '.join([r['question']] + [r[f'mc_answer{i}'] for i in range(1, 5)])) for r in ds]
        sets[f'belebele_{lang}_passages'] = list(passages.items())
    lcb = read_jsonl(EVAL / 'lcb_mono.jsonl')
    sets['lcb_mono'] = [(r['id'], r['prompt']) for r in lcb]
    for split in ('val', 'test'):
        rows = read_jsonl(PROCESSED / f'{split}.jsonl')
        sets[f'heldout_{split}'] = [(r['id'], user_turn(r) + ' ' + r['output']) for r in rows]
    # Paper 2: the native prompt set and the held-out passages it was written from (present once built)
    native = EVAL / 'native_prompts.jsonl'
    if native.exists():
        sets['native_prompts'] = [(r['id'], user_turn(r)) for r in read_jsonl(native)]
    for path in sorted((EVAL.parent / 'raw' / 'native').glob('heldout-*.jsonl')):
        sets[f'native_{path.stem}'] = [(r['id'], r['text']) for r in read_jsonl(path)]
    return sets


def main() -> None:
    train = read_jsonl(PROCESSED / 'train.jsonl')
    grams = train_ngrams(train)
    report = {'n': N, 'train_rows': len(train), 'train_ngrams': len(grams), 'sets': {}}
    for name, items in eval_sets().items():
        report['sets'][name] = check(items, grams)
        r = report['sets'][name]
        print(f"{name:32s} items={r['items']:5d} flagged={r['flagged']:4d} short={r['too_short_to_check']}")
    write_json(RESULTS / 'contamination' / 'overlap.json', report)


if __name__ == '__main__':
    main()

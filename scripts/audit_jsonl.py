#!/usr/bin/env python3
"""Dependency-free exact-duplicate audit for local Kazakh SFT JSONL.

This is a *first* check, not a substitute for MinHash/semantic near-duplicate,
source-level split, benchmark decontamination, or native-speaker data review.
"""
from __future__ import annotations
import argparse
import json
import re
import unicodedata
from pathlib import Path

FIELDS = ('instruction', 'response')


def normalize(value: str) -> str:
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', value)).strip().casefold()


def load_records(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValueError(f'File not found: {path}')
    records = []
    ids = set()
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f'{path}:{number}: invalid JSON: {exc}') from exc
        if not isinstance(record, dict):
            raise ValueError(f'{path}:{number}: expected JSON object')
        for key in FIELDS:
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError(f'{path}:{number}: missing nonempty string {key!r}')
        record_id = record.get('id', f'{path.name}:{number}')
        if record_id in ids:
            raise ValueError(f'{path}:{number}: duplicate id {record_id!r}')
        ids.add(record_id)
        records.append(record)
    if not records:
        raise ValueError(f'{path}: no valid examples')
    return records


def record_key(record: dict) -> str:
    return normalize(record['instruction']) + '\u241f' + normalize(record['response'])


def audit(train: list[dict], valid: list[dict]) -> dict:
    tr_pairs = [record_key(x) for x in train]
    va_pairs = [record_key(x) for x in valid]
    tr_prompts = [normalize(x['instruction']) for x in train]
    va_prompts = [normalize(x['instruction']) for x in valid]
    return {
        'train_rows': len(train), 'val_rows': len(valid),
        'duplicate_pairs_in_train': len(tr_pairs) - len(set(tr_pairs)),
        'duplicate_pairs_in_val': len(va_pairs) - len(set(va_pairs)),
        'shared_train_val_pairs': len(set(tr_pairs) & set(va_pairs)),
        'shared_train_val_instructions': len(set(tr_prompts) & set(va_prompts)),
        'note': 'Exact normalized matching only; near-duplicate/semantic/benchmark leakage NOT audited.',
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--val', type=Path, required=True)
    args = parser.parse_args()
    result = audit(load_records(args.train), load_records(args.val))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if any(result[name] > 0 for name in (
            'duplicate_pairs_in_train', 'duplicate_pairs_in_val',
            'shared_train_val_pairs', 'shared_train_val_instructions')):
        raise SystemExit('AUDIT FAILED: review duplicate examples/overlapping instructions.')
    print('Basic exact-duplicate audit passed; further checks still required.')


if __name__ == '__main__':
    main()

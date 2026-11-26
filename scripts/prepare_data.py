#!/usr/bin/env python3
"""Work item 1: deduplicate and split the training set (P1-M1 Setup table).

- Load AmanMussa/kazakh-instruction-v2 at the pinned revision.
- Drop rows with an empty instruction or output.
- Exact dedup: identical (instruction, input, output) after NFC, whitespace collapsing, case folding.
- Near dedup: MinHash LSH on word 3-gram shingles of instruction + input, Jaccard >= 0.85;
  keep the first row in dataset order.
- Split: sort by SHA-256 of the normalized instruction; first 500 validation, next 500 test;
  from the rest draw 20,000 training rows once with seed 20261031 (independent of the training seed).
- Rows whose normalized instruction also occurs in val/test are removed from the training pool,
  so no instruction straddles splits.

Writes data/processed/{train,val,test}.jsonl and data/manifest.json.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATA, N_TEST, N_TRAIN, N_VAL, PROCESSED, SPLIT_SEED, TRAIN_DATASET,  # noqa: E402
                    TRAIN_DATASET_REVISION, TRAIN_FILE, instruction_hash, normalize_text, sha256_file,
                    user_turn, write_json, write_jsonl)

NUM_PERM = 128
NEAR_THRESHOLD = 0.85


def shingles(text: str, n: int = 3) -> set[str]:
    words = normalize_text(text).split()
    if len(words) < n:
        return {' '.join(words)} if words else {''}
    return {' '.join(words[i:i + n]) for i in range(len(words) - n + 1)}


def exact_dedup(rows: list[dict]) -> tuple[list[dict], int]:
    seen, kept = set(), []
    for row in rows:
        key = tuple(normalize_text(row.get(k, '')) for k in ('instruction', 'input', 'output'))
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept, len(rows) - len(kept)


def near_dedup(rows: list[dict], threshold: float = NEAR_THRESHOLD, num_perm: int = NUM_PERM
               ) -> tuple[list[dict], int]:
    """Keep the first row of every near-duplicate group, in dataset order.

    LSH proposes candidates; the estimated Jaccard of the MinHash pair is then checked
    against the threshold so that LSH banding false positives are not dropped.
    """
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept, hashes = [], {}
    for idx, row in enumerate(rows):
        mh = MinHash(num_perm=num_perm, seed=1)
        for sh in shingles(user_turn(row)):
            mh.update(sh.encode('utf-8'))
        if any(hashes[c].jaccard(mh) >= threshold for c in lsh.query(mh)):
            continue
        key = str(idx)
        lsh.insert(key, mh)
        hashes[key] = mh
        kept.append(row)
    return kept, len(rows) - len(kept)


def split(rows: list[dict]) -> dict[str, list[dict]]:
    ordered = sorted(rows, key=lambda r: (instruction_hash(r['instruction']), r['_row']))
    val, test = ordered[:N_VAL], ordered[N_VAL:N_VAL + N_TEST]
    held = {instruction_hash(r['instruction']) for r in val + test}
    pool = [r for r in ordered[N_VAL + N_TEST:] if instruction_hash(r['instruction']) not in held]
    pool.sort(key=lambda r: r['_row'])  # dataset order before sampling
    rng = random.Random(SPLIT_SEED)
    train = sorted(rng.sample(pool, N_TRAIN), key=lambda r: r['_row'])
    return {'train': train, 'val': val, 'test': test, '_pool_size': len(pool),
            '_dropped_shared_instruction': len(ordered) - N_VAL - N_TEST - len(pool)}


def load_raw(local: Path | None) -> tuple[list[dict], Path]:
    if local is None:
        from huggingface_hub import hf_hub_download
        local = Path(hf_hub_download(TRAIN_DATASET, TRAIN_FILE, repo_type='dataset',
                                     revision=TRAIN_DATASET_REVISION))
    import json
    rows = json.loads(Path(local).read_text(encoding='utf-8'))
    return rows, Path(local)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--raw', type=Path, help='local copy of kaz_instructions.json (else download)')
    args = parser.parse_args()

    raw, raw_path = load_raw(args.raw)
    rows = []
    for i, r in enumerate(raw):
        row = {k: (r.get(k) or '') for k in ('instruction', 'input', 'output')}
        if row['instruction'].strip() and row['output'].strip():
            row['_row'] = i
            rows.append(row)
    n_raw, n_nonempty = len(raw), len(rows)
    rows, n_exact = exact_dedup(rows)
    rows, n_near = near_dedup(rows)
    parts = split(rows)

    out = {}
    for name in ('train', 'val', 'test'):
        path = PROCESSED / f'{name}.jsonl'
        write_jsonl(path, [{'id': f"amk-{r['_row']}", 'instruction': r['instruction'], 'input': r['input'],
                            'output': r['output']} for r in parts[name]])
        out[name] = {'path': str(path.relative_to(DATA.parent)), 'rows': len(parts[name]),
                     'sha256': sha256_file(path)}
    manifest = {
        'dataset': TRAIN_DATASET, 'revision': TRAIN_DATASET_REVISION, 'file': TRAIN_FILE,
        'raw_sha256': sha256_file(raw_path),
        'counts': {'raw': n_raw, 'nonempty': n_nonempty, 'exact_duplicates_removed': n_exact,
                   'near_duplicates_removed': n_near, 'after_dedup': len(rows),
                   'train_pool': parts['_pool_size'],
                   'pool_rows_dropped_for_shared_instruction': parts['_dropped_shared_instruction']},
        'near_dedup': {'method': 'MinHash LSH, word 3-gram shingles of instruction+input',
                       'threshold': NEAR_THRESHOLD, 'num_perm': NUM_PERM, 'minhash_seed': 1},
        'split': {'rule': 'sort by sha256(normalized instruction); first 500 val, next 500 test; '
                          'train sampled from the rest', 'seed': SPLIT_SEED},
        'files': out,
    }
    write_json(DATA / 'manifest.json', manifest)
    print(manifest)


if __name__ == '__main__':
    main()

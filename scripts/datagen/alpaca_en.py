#!/usr/bin/env python3
"""Paper 1 exploratory control: cell E, the English originals of the training examples
(vault: Decision Log 2026-12-06 "English-Alpaca control").

The training set is Stanford Alpaca machine-translated into Kazakh (dataset card). Its rows keep the order
of `alpaca_data.json` up to a few insertions and deletions, so the id `amk-<i>` of a Kazakh row maps to the
English row `i + offset`, where the offset is a step function of `i`. Embedding similarity alone is too
weak to align short rows (multilingual-e5-small scores unrelated pairs near 0.77 and correct short pairs
as low as 0.74), so the rule uses row order, anchored by confident matches:

1. Anchor: the best English row at offsets -WINDOW_LO..+WINDOW_HI is also the nearest English row overall,
   with similarity at least MIN_SIM. An anchor between two anchors that agree with each other but not with
   it is demoted (an isolated coincidence).
2. A row between two anchors with the same offset takes that offset.
3. A row between anchors with different offsets (an insertion or deletion lies between them) is aligned only
   if one of the two offsets gives its best English row inside the window; otherwise it is dropped.

Rows that fail (Kazakhstan-specific additions, rows next to an insertion) are dropped, not replaced. The
output keeps the Kazakh row's id, so E and T can be joined row by row. `build` also reports an independent
check that the rule does not use: the share of aligned pairs whose digit strings agree.

Two steps, because the embedding needs a GPU (or patience):
  alpaca_en.py embed --alpaca alpaca_data.json --out-dir DIR [--device cuda]
  alpaca_en.py build --alpaca alpaca_data.json --emb-dir DIR
`build` writes data/p2/en/train.jsonl and manifest.json (counts and sha256 only).
Alpaca is CC BY-NC 4.0: the file stays out of git (data/p2/ is ignored).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from common import PROCESSED, read_jsonl, sha256_file, write_jsonl  # noqa: E402

EMBED_MODEL = 'intfloat/multilingual-e5-small'
EMBED_REVISION = None  # filled into the manifest from the resolved snapshot at embed time
WINDOW_LO, WINDOW_HI = 260, 20
MIN_SIM = 0.80
MAX_TOKENS = 256


def row_text(row: dict) -> str:
    return 'query: ' + ' '.join(x for x in (row['instruction'], row.get('input', ''), row['output']) if x)


def row_index(row: dict) -> int:
    return int(row['id'].split('-')[1])


def window(i: int, n_en: int, lo: int = WINDOW_LO, hi: int = WINDOW_HI) -> range:
    return range(max(0, i - lo), min(n_en, i + hi + 1))


def is_anchor(window_best: int, window_sim: float, global_best: int, min_sim: float = MIN_SIM) -> bool:
    return window_best == global_best and window_sim >= min_sim


def demote_isolated(offsets: list[int | None]) -> list[int | None]:
    """Drop an anchor that sits between two anchors which agree with each other but not with it."""
    pos = [k for k, o in enumerate(offsets) if o is not None]
    out = list(offsets)
    for a in range(1, len(pos) - 1):
        prev, cur, nxt = offsets[pos[a - 1]], offsets[pos[a]], offsets[pos[a + 1]]
        if prev == nxt != cur:
            out[pos[a]] = None
    return out


def fill(offsets: list[int | None], window_offsets: list[int]) -> list[int | None]:
    """Offsets for every row (rows in ascending id order). `offsets` holds anchors; `window_offsets` the
    offset of each row's best English row inside the window. A row between anchors that agree takes their
    offset; between anchors that disagree it needs its own window best to be one of the two."""
    n = len(offsets)
    prev: list[int | None] = [None] * n
    nxt: list[int | None] = [None] * n
    last = None
    for k in range(n):
        if offsets[k] is not None:
            last = offsets[k]
        prev[k] = last
    last = None
    for k in range(n - 1, -1, -1):
        if offsets[k] is not None:
            last = offsets[k]
        nxt[k] = last
    out = []
    for k in range(n):
        if offsets[k] is not None:
            out.append(offsets[k])
        elif prev[k] is not None and prev[k] == nxt[k]:
            out.append(prev[k])
        elif window_offsets[k] in (prev[k], nxt[k]) and window_offsets[k] is not None:
            out.append(window_offsets[k])
        else:
            out.append(None)
    return out


def align(kk_idx: list[int], kk_emb, en_emb, min_sim: float = MIN_SIM) -> list[dict]:
    """One dict per Kazakh row: en (index or None), how (anchor | between | edge), sim of the chosen pair,
    window_best, global_best."""
    import numpy as np
    if kk_idx != sorted(kk_idx):
        raise ValueError('rows must be in ascending id order')
    n_en = en_emb.shape[0]
    raw = []
    for start in range(0, len(kk_idx), 2048):
        block = kk_emb[start:start + 2048] @ en_emb.T
        for k, i in enumerate(kk_idx[start:start + 2048]):
            sims = block[k]
            w = window(i, n_en)
            wb = w.start + int(np.argmax(sims[w.start:w.stop]))
            raw.append((wb, float(sims[wb]), int(np.argmax(sims))))
    anchors = demote_isolated([wb - i if is_anchor(wb, ws, gb, min_sim) else None
                               for i, (wb, ws, gb) in zip(kk_idx, raw)])
    filled = fill(anchors, [wb - i for i, (wb, _, _) in zip(kk_idx, raw)])
    out = []
    for k, (i, (wb, ws, gb)) in enumerate(zip(kk_idx, raw)):
        off = filled[k]
        j = None if off is None or not 0 <= i + off < n_en else i + off
        how = None if j is None else 'anchor' if anchors[k] is not None else 'between' if j != wb else 'between_window_best'
        out.append({'en': j, 'how': how, 'sim': None if j is None else float(kk_emb[k] @ en_emb[j]),
                    'window_best': wb, 'global_best': gb})
    return out


def digits(text: str) -> tuple:
    import re
    return tuple(sorted(re.findall(r'\d+', text)))


def digit_agreement(pairs: list[tuple[dict, dict]]) -> dict:
    """Share of pairs with equal digit strings in instruction + input, among pairs where either side has digits."""
    with_digits = agree = 0
    for kk_row, en_row in pairs:
        a = digits(kk_row['instruction'] + ' ' + kk_row.get('input', ''))
        b = digits(en_row['instruction'] + ' ' + en_row.get('input', ''))
        if a or b:
            with_digits += 1
            agree += a == b
    return {'pairs_with_digits': with_digits, 'agree': agree, 'share': round(agree / max(1, with_digits), 4)}


def embed(rows: list[dict], device: str):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
    model = AutoModel.from_pretrained(EMBED_MODEL).eval().to(device)
    texts = [row_text(r) for r in rows]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    emb = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(order), 256):
            idx = order[s:s + 256]
            batch = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_TOKENS,
                        return_tensors='pt').to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch['attention_mask'].unsqueeze(-1).float()
            pooled = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
            emb[idx] = pooled.float().cpu().numpy()
    return emb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('embed')
    e.add_argument('--alpaca', type=Path, required=True)
    e.add_argument('--out-dir', type=Path, required=True)
    e.add_argument('--device', default='cuda')
    b = sub.add_parser('build')
    b.add_argument('--alpaca', type=Path, required=True)
    b.add_argument('--emb-dir', type=Path, required=True)
    b.add_argument('--out', default='en')
    a = ap.parse_args()

    import numpy as np
    kk = list(read_jsonl(PROCESSED / 'train.jsonl'))
    en = json.loads(a.alpaca.read_text(encoding='utf-8'))
    if a.cmd == 'embed':
        a.out_dir.mkdir(parents=True, exist_ok=True)
        np.save(a.out_dir / 'kk.npy', embed(kk, a.device))
        np.save(a.out_dir / 'en.npy', embed(en, a.device))
        print('embedded', len(kk), len(en))
        return

    kk_emb, en_emb = np.load(a.emb_dir / 'kk.npy'), np.load(a.emb_dir / 'en.npy')
    if kk_emb.shape[0] != len(kk) or en_emb.shape[0] != len(en):
        raise SystemExit('embeddings do not match the row counts')
    idx = [row_index(r) for r in kk]
    res = align(idx, kk_emb, en_emb)
    rows, pairs, offsets, used, how = [], [], Counter(), Counter(), Counter()
    for m in res:
        if m['en'] is not None:
            used[m['en']] += 1
    for r, i, m in zip(kk, idx, res):
        if m['en'] is None or used[m['en']] > 1:  # two Kazakh rows claiming one English row: keep neither
            continue
        offsets[m['en'] - i] += 1
        how[m['how']] += 1
        src = en[m['en']]
        rows.append({'id': r['id'], 'instruction': src['instruction'], 'input': src.get('input', ''),
                     'output': src['output']})
        pairs.append((r, src))
    out = ROOT / 'data' / 'p2' / a.out
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / 'train.jsonl', rows)
    write_jsonl(out / 'alignment.jsonl', [{'id': r['id'], **m} for r, m in zip(kk, res)])
    shifted = [(r, en[(m['en'] + 1) % len(en)]) for r, m in zip(kk, res) if m['en'] is not None]
    manifest = {
        'name': a.out,
        'purpose': 'Paper 1 exploratory control E: English originals of the training examples',
        'source': {'file': 'alpaca_data.json (github.com/tatsu-lab/stanford_alpaca, CC BY-NC 4.0)',
                   'sha256': sha256_file(a.alpaca), 'rows': len(en)},
        'pool': {'path': 'data/processed/train.jsonl', 'sha256': sha256_file(PROCESSED / 'train.jsonl'),
                 'rows': len(kk)},
        'embedding': {'model': EMBED_MODEL, 'max_tokens': MAX_TOKENS},
        'rule': {'window': [-WINDOW_LO, WINDOW_HI], 'min_sim': MIN_SIM,
                 'text': 'anchors (window best == global nearest, sim >= min_sim, not isolated); rows between '
                         'agreeing anchors take their offset; rows between disagreeing anchors need their '
                         'window best at one of the two offsets'},
        'rows': len(rows), 'dropped': len(kk) - len(rows),
        'dropped_unaligned': sum(m['en'] is None for m in res),
        'dropped_shared_english_row': sum(m['en'] is not None and used[m['en']] > 1 for m in res),
        'how': dict(how),
        'offsets': {str(k): v for k, v in sorted(offsets.items(), key=lambda kv: -kv[1])[:8]},
        'check_digits': digit_agreement(pairs),
        'check_digits_shifted_by_one_row': digit_agreement(shifted),
        'train_sha256': sha256_file(out / 'train.jsonl'),
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()

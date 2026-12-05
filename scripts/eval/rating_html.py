#!/usr/bin/env python3
"""Offline rating sheet (vault: 4 Experiments/P2-J1): one self-contained HTML file with the 120 items, and a
reader for the marks you save into it.

  build [--out PATH]   write the sheet from data/p2/rating/{train_items,pairs}.jsonl
                       (default data/p2/rating/kazakh-rating-sheet.html; git-ignored)
  read PATH            extract your marks from a saved sheet into data/p2/rating/human/:
                       pairs_human.jsonl ({id, label} with label a/b/tie, the input of `judge.py agree`),
                       train_human.jsonl ({id, score} with score 1-3), marks_raw.json (everything, with notes)
                       and prints the counts. Refuses a sheet whose items differ from data/p2/rating.

The page keeps marks in the browser as you click; its "Save file" button writes them into the HTML itself
(<script id="saved-marks">), so the saved file alone carries the ratings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RATING = ROOT / 'data' / 'p2' / 'rating'
TEMPLATE = Path(__file__).with_name('rating_page.html')
EX_FIELDS = ('id', 'task', 'instruction', 'input', 'output', 'passage', 'passage_url')
PR_FIELDS = ('id', 'prompt', 'answer_a', 'answer_b')
BLOCK = r'<script type="application/json" id="{}">(.*?)</script>'


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def items() -> tuple[list[dict], list[dict]]:
    ex = [{k: r[k] for k in EX_FIELDS} for r in read_jsonl(RATING / 'train_items.jsonl')]
    pr = [{k: r[k] for k in PR_FIELDS} for r in read_jsonl(RATING / 'pairs.jsonl')]
    return ex, pr


def embed(obj) -> str:
    """JSON safe inside a <script> block."""
    return json.dumps(obj, ensure_ascii=False).replace('<', '\\u003c')


def build_html(ex: list[dict], pr: list[dict], marks: dict | None = None) -> str:
    t = TEMPLATE.read_text(encoding='utf-8')
    for key, val in (('__EXAMPLES__', ex), ('__PAIRS__', pr), ('__MARKS__', marks or {})):
        assert t.count(key) == 1, key
        t = t.replace(key, embed(val))
    return t


def block(html: str, name: str):
    m = re.search(BLOCK.format(name), html, re.S)
    if not m:
        raise SystemExit(f'no "{name}" block: not a rating sheet saved from this page')
    return json.loads(m.group(1))


def digest(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def parse_marks(html: str, ex: list[dict], pr: list[dict]) -> dict:
    if digest(block(html, 'data-ex')) != digest(ex) or digest(block(html, 'data-pr')) != digest(pr):
        raise SystemExit('the items in this sheet differ from data/p2/rating; refusing to read')
    marks = block(html, 'saved-marks')
    ex_ids, pr_ids = {r['id'] for r in ex}, {r['id'] for r in pr}
    pairs, train = [], []
    for r in pr:
        v = (marks.get(r['id']) or {}).get('value')
        if v in ('a', 'b', 'tie'):
            pairs.append({'id': r['id'], 'label': v})
    for r in ex:
        v = (marks.get(r['id']) or {}).get('value')
        if v in ('1', '2', '3'):
            train.append({'id': r['id'], 'score': int(v)})
    unknown = sorted(set(marks) - ex_ids - pr_ids)
    return {'pairs': pairs, 'train': train, 'raw': marks, 'unknown': unknown}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--out', type=Path, default=RATING / 'kazakh-rating-sheet.html')
    r = sub.add_parser('read')
    r.add_argument('path', type=Path)
    r.add_argument('--out-dir', type=Path, default=RATING / 'human')
    a = ap.parse_args(argv)
    ex, pr = items()
    if a.cmd == 'build':
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(build_html(ex, pr), encoding='utf-8')
        print(f'wrote {a.out} ({len(ex)} examples, {len(pr)} pairs)')
        return
    res = parse_marks(a.path.read_text(encoding='utf-8'), ex, pr)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (('pairs_human.jsonl', res['pairs']), ('train_human.jsonl', res['train'])):
        (a.out_dir / name).write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
    (a.out_dir / 'marks_raw.json').write_text(json.dumps(res['raw'], ensure_ascii=False, indent=1), encoding='utf-8')
    notes = sum(bool((m or {}).get('note', '').strip()) for m in res['raw'].values())
    print(json.dumps({'pairs_marked': len(res['pairs']), 'examples_marked': len(res['train']),
                      'of': [len(pr), len(ex)], 'notes': notes, 'unknown_ids': res['unknown'],
                      'out_dir': str(a.out_dir)}, indent=1))


if __name__ == '__main__':
    sys.exit(main())

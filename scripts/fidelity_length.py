"""Exploratory: does the Kazakh-fidelity drop come from short answers? (held-out set only).

For each untuned model and each chosen-lr r16 variant (seeds pooled): median new tokens, GlotLID kaz_Cyrl share
over all answers, share of answers under 20 new tokens, and kaz_Cyrl share among answers of 20+ tokens.
Also counts the non-kaz_Cyrl labels. Prints no model text. Usage: python -I scripts/fidelity_length.py
"""
from __future__ import annotations

import collections
import json
import statistics as st
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / 'results'
CHOSEN = {'lora': '2e-3', 'dora': '2e-3', 'qlora': '2e-3', 'rslora': '5e-4'}
MIN_TOK = 20


def load(run):
    return [json.loads(l) for l in open(RES / run / 'predictions' / 'heldout.jsonl', encoding='utf-8')]


def row(name, rows):
    toks = [r['new_tokens'] for r in rows]
    long = [r for r in rows if r['new_tokens'] >= MIN_TOK]
    kaz = lambda rs: 100 * sum(r['glotlid'] == 'kaz_Cyrl' for r in rs) / len(rs)
    other = collections.Counter(r['glotlid'] for r in rows if r['glotlid'] != 'kaz_Cyrl').most_common(4)
    print(f"| {name} | {len(rows)} | {st.median(toks):.0f} | {kaz(rows):.1f} | {100 * (1 - len(long) / len(rows)):.1f} | "
          f"{kaz(long):.1f} | {', '.join(f'{k} {v}' for k, v in other)} |")


print(f'| Variant | answers | median new tokens | kaz_Cyrl % (all) | % under {MIN_TOK} tokens | '
      f'kaz_Cyrl % ({MIN_TOK}+ tokens) | top other labels |')
print('|---|---|---|---|---|---|---|')
for m in ['0.6b', '1.7b', '4b']:
    row(f'{m} untuned', load(f'p1-{m}-untuned'))
    for meth, lr in CHOSEN.items():
        rows = [r for s in (1, 2, 3) for r in load(f'p1-{m}-{meth}-r16-lr{lr}-s{s}')]
        row(f'{m} {meth} (3 seeds)', rows)

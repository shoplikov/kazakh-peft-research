"""Exploratory: share of held-out answers with a missing space after a sentence period (".Бұл"), a formatting
artifact of the training data, in the references and in each run's outputs (seed 1). Prints no text.
Usage: python -I scripts/artifact_rate.py
"""
import json
import re
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / 'results'
PAT = re.compile(r'[а-яәғқңөұүһі]\.[А-ЯӘҒҚҢӨҰҮҺІ]')
CHOSEN = {'lora': '2e-3', 'rslora': '5e-4', 'dora': '2e-3', 'qlora': '2e-3'}


def rate(run, key):
    rows = [json.loads(l) for l in open(RES / run / 'predictions' / 'heldout.jsonl', encoding='utf-8')]
    return 100 * sum(bool(PAT.search(r[key])) for r in rows) / len(rows)


print('| Run | answers with ".X" artifact (%) |\n|---|---|')
print(f"| references (held-out) | {rate('p1-4b-untuned', 'ref'):.1f} |")
for m in ['0.6b', '1.7b', '4b']:
    print(f"| {m} untuned | {rate(f'p1-{m}-untuned', 'hyp'):.1f} |")
    for meth, lr in CHOSEN.items():
        vals = [rate(f'p1-{m}-{meth}-r16-lr{lr}-s{s}', 'hyp') for s in (1, 2, 3)]
        print(f"| {m} {meth} (seeds 1–3) | {' / '.join(f'{v:.1f}' for v in vals)} |")

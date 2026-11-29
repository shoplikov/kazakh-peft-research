"""Hand error analysis sheet (vault: 4 Experiments/P1-H1). Draws 30 held-out items with a fixed seed and prints
the instruction, input, reference and each system's answer as Markdown. Usage: error_sample.py RUN [RUN ...]"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED, N = 20261130, 30


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def main(runs):
    test = read_jsonl(ROOT / 'data/processed/test.jsonl')
    ids = random.Random(SEED).sample([r['id'] for r in test], N)
    by_id = {r['id']: r for r in test}
    preds = {run: {p['id']: p for p in read_jsonl(ROOT / 'results' / run / 'predictions/heldout.jsonl')} for run in runs}
    for k, i in enumerate(ids, 1):
        r = by_id[i]
        print(f'## {k}. {i}\n\n**Instruction:** {r["instruction"]}\n')
        if r.get('input'):
            print(f'**Input:** {r["input"]}\n')
        print(f'**Reference:** {r["output"]}\n')
        for run in runs:
            p = preds[run][i]
            print(f'**{run}** ({p["new_tokens"]} tokens, {p["glotlid"]}, finished {p["finished"]}): {p["hyp"]}\n')




def tally(labels_path='data/analysis/p1_h1_labels.json', runs=('p1-1.7b-untuned', 'p1-1.7b-lora-r16-lr2e-3-s1',
                                                              'p1-1.7b-lora-r16-lr5e-4-s1')):
    """Counts per label and system, plus objective checks on the same 30 items: answers cut at the token limit,
    GlotLID labels other than kaz_Cyrl, and a missing space after a sentence period (an artifact of the references)."""
    import re
    from collections import Counter
    lab = json.loads((ROOT / labels_path).read_text(encoding='utf-8'))
    test = read_jsonl(ROOT / 'data/processed/test.jsonl')
    ids = random.Random(SEED).sample([r['id'] for r in test], N)
    by_id = {r['id']: r for r in test}
    nospace = re.compile(r'[а-яәіңғүұқөһ]\.[А-ЯӘІҢҒҮҰҚӨҺ]')
    print('refs with a missing space after a period:', sum(bool(nospace.search(by_id[i]['output'])) for i in ids))
    for key, run in zip('UAB', runs):
        preds = {p['id']: p for p in read_jsonl(ROOT / 'results' / run / 'predictions/heldout.jsonl')}
        c = Counter(l for item in lab['items'].values() for l in item[key])
        sample = [preds[i] for i in ids]
        print(run, dict(sorted(c.items())), '| cut at limit', sum(not p['finished'] for p in sample),
              '| non-kaz GlotLID', sum(p['glotlid'] != 'kaz_Cyrl' for p in sample),
              '| missing space', sum(bool(nospace.search(p['hyp'])) for p in sample))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--tally']:
        tally()
    else:
        main(sys.argv[1:])

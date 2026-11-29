"""Exploratory (2026-11-29): does the FLORES+ en->kk gain survive cutting each output to its first
non-empty line? Untuned outputs often run on past the translation to the token limit. Scores only."""
import collections, glob, json, re, statistics as st
from pathlib import Path
import sacrebleu
RES = Path(__file__).resolve().parents[1] / 'results'
def first_line(s):
    return next((l for l in s.strip().splitlines() if l.strip()), '')
agg = collections.defaultdict(list)
for d in sorted(glob.glob(str(RES / 'p1-*'))):
    rid = Path(d).name
    m = re.fullmatch(r'p1-(0\.6b|1\.7b|4b)-(?:(untuned)|(lora|rslora|dora|qlora)-r16-lr(2e-3|5e-4)-s[123])', rid)
    f = Path(d, 'predictions/flores_en_kk.jsonl')
    if not m or not f.exists(): continue
    meth = m[2] or m[3]
    if meth != 'untuned' and {'rslora': '5e-4'}.get(meth, '2e-3') != m[4]: continue
    rows = [json.loads(l) for l in open(f, encoding='utf-8')]
    refs = [[r['ref'] for r in rows]]
    full = sacrebleu.corpus_chrf([r['hyp'] for r in rows], refs, word_order=2).score
    first = sacrebleu.corpus_chrf([first_line(r['hyp']) for r in rows], refs, word_order=2).score
    unf = 100 * sum(not r['finished'] for r in rows) / len(rows)
    lines = st.mean(len([l for l in r['hyp'].splitlines() if l.strip()]) for r in rows)
    agg[(m[1], meth)].append((full, first, unf, lines))
print('| model | variant | n | chrF++ full | chrF++ first line | at token limit % | mean non-empty lines |')
print('|---|---|---|---|---|---|---|')
for k, v in sorted(agg.items()):
    print(f'| {k[0]} | {k[1]} | {len(v)} | ' + ' | '.join(f'{st.mean(x[i] for x in v):.1f}' for i in range(4)) + ' |')

"""Exploratory (review 2026-11-29, M4): analyzer acceptance by token, by type (deduplicated per output),
and over finished (non-looping) outputs only, each relative to the FLORES+ Kazakh references. Review 2026-12-05
(M5) added token and type acceptance over outputs GlotLID labels kaz_Cyrl only.
Counts only; no text is printed. Usage: python -I scripts/apertium_robustness.py"""
import collections, glob, json, re, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'eval'))
import metrics as M
RES = Path(__file__).resolve().parents[1] / 'results'

def counts(texts):
    tok = [0, 0]; typ = [0, 0]
    for t in texts:
        ws = M.cyrillic_words(t)
        tok[0] += sum(M.accepted(w) for w in ws); tok[1] += len(ws)
        u = set(ws); typ[0] += sum(M.accepted(w) for w in u); typ[1] += len(u)
    return tok[0] / tok[1], typ[0] / typ[1]

ref_rows = [json.loads(l) for l in open(RES / 'p1-0.6b-untuned/predictions/flores_en_kk.jsonl', encoding='utf-8')]
ref_tok, ref_typ = counts(r['ref'] for r in ref_rows)
print(f'references: token {100*ref_tok:.1f}%, type {100*ref_typ:.1f}%')
agg = collections.defaultdict(list)
for d in sorted(glob.glob(str(RES / 'p1-*'))):
    rid = Path(d).name
    m = re.fullmatch(r'p1-(0\.6b|1\.7b|4b)-(?:(untuned)|(lora|rslora|dora|qlora)-r16-lr(2e-3|5e-4)-s[123])', rid)
    if not m or not Path(d, 'predictions/heldout.jsonl').exists(): continue
    meth = m[2] or m[3]
    if meth != 'untuned' and {'rslora': '5e-4'}.get(meth, '2e-3') != m[4]: continue
    rows = [json.loads(l) for f in ('flores_en_kk', 'heldout') for l in open(Path(d, f'predictions/{f}.jsonl'), encoding='utf-8')]
    tok, typ = counts(r['hyp'] for r in rows)
    fin_tok, _ = counts(r['hyp'] for r in rows if r.get('finished', True))
    unfinished = 100 * sum(not r.get('finished', True) for r in rows) / len(rows)
    kk_tok, kk_typ = counts(r['hyp'] for r in rows if r.get('glotlid') == 'kaz_Cyrl')
    kk_share = 100 * sum(r.get('glotlid') == 'kaz_Cyrl' for r in rows) / len(rows)
    agg[(m[1], meth)].append((100 * tok / ref_tok, 100 * typ / ref_typ, 100 * fin_tok / ref_tok, unfinished,
                              100 * kk_tok / ref_tok, 100 * kk_typ / ref_typ, kk_share))
print('| model | variant | n | token rel. | type rel. | finished-only token rel. | unfinished % | kaz-only token rel. | kaz-only type rel. | kaz share % |')
print('|---|---|---|---|---|---|---|---|---|---|')
for (mk, meth), v in sorted(agg.items()):
    cols = [st.mean(x[i] for x in v) for i in range(7)]
    print(f'| {mk} | {meth} | {len(v)} | ' + ' | '.join(f'{c:.1f}' for c in cols) + ' |')

# Share of FLORES+ kk->en outputs that are mainly Latin script (counts only; no text printed).
import glob, json, re, statistics as st, sys, collections
res = sys.argv[1]
def latin_major(s):
    lat = len(re.findall(r'[A-Za-z]', s)); cyr = len(re.findall(r'[Ѐ-ӿ]', s))
    return lat > cyr
agg = collections.defaultdict(list)
for f in sorted(glob.glob(f'{res}/p1-*/predictions/flores_kk_en.jsonl')):
    rid = f.split('/')[-3]
    m = re.match(r'p1-(\d\.?\d?b)-(lora|rslora|dora|qlora|untuned)(?:-r(\d+)-lr([\de-]+)-s(\d))?', rid)
    if not m or rid.endswith(('smoke','rerun')): continue
    rows = [json.loads(l) for l in open(f, encoding='utf-8')]
    share = 100 * sum(latin_major(r['hyp']) for r in rows) / len(rows)
    agg[(m[1], m[2], m[3], m[4])].append(share)
for k, v in sorted(agg.items()):
    print(k, len(v), f'{st.mean(v):.1f}', [f'{x:.1f}' for x in v])

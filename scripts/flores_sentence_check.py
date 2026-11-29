"""Exploratory (2026-11-30, review 2026-11-30 M4): FLORES+ en->kk outputs are single lines that often run to the
256-token limit, so the first-line cut changes nothing (flores_length_check.py). This cuts each output after its
first sentence end (. ! ? followed by whitespace or end), and separately before the first repeated word 4-gram
(reference-free loop removal), and reports chrF++ on the cut text, plus the share of
looping outputs (metrics.degenerate_loop) and the mean hypothesis/reference character ratio. Scores only."""
import collections, glob, json, re, statistics as st, sys
from pathlib import Path
import sacrebleu
sys.path.insert(0, str(Path(__file__).resolve().parent / 'eval'))
from metrics import degenerate_loop  # noqa: E402
RES = Path(__file__).resolve().parents[1] / 'results'
SENT = re.compile(r'^(.+?[.!?])(?:\s|$)', re.S)
def first_sentence(s):
    s = s.strip()
    m = SENT.match(s)
    return m[1] if m else s
def before_repeat(s, n=4):
    """Text up to the start of the first word n-gram that already occurred (removes the loop)."""
    w = s.split(); seen = set()
    for i in range(len(w) - n + 1):
        g = tuple(w[i:i + n])
        if g in seen:
            return ' '.join(w[:i])
        seen.add(g)
    return s.strip()
agg = collections.defaultdict(list)
for d in sorted(glob.glob(str(RES / 'p1-*'))):
    m = re.fullmatch(r'p1-(0\.6b|1\.7b|4b)-(?:(untuned)|(lora|rslora|dora|qlora)-r16-lr(2e-3|5e-4)-s[123])', Path(d).name)
    f = Path(d, 'predictions/flores_en_kk.jsonl')
    if not m or not f.exists(): continue
    meth = m[2] or f'{m[3]} {m[4]}'
    rows = [json.loads(l) for l in open(f, encoding='utf-8')]
    refs = [[r['ref'] for r in rows]]
    full = sacrebleu.corpus_chrf([r['hyp'] for r in rows], refs, word_order=2).score
    cut = sacrebleu.corpus_chrf([first_sentence(r['hyp']) for r in rows], refs, word_order=2).score
    loop = 100 * st.mean(degenerate_loop(r['hyp'], r['finished']) for r in rows)
    ratio = st.median(len(r['hyp']) / max(1, len(r['ref'])) for r in rows)
    cratio = st.median(len(first_sentence(r['hyp'])) / max(1, len(r['ref'])) for r in rows)
    norep = sacrebleu.corpus_chrf([before_repeat(r['hyp']) for r in rows], refs, word_order=2).score
    nratio = st.median(len(before_repeat(r['hyp'])) / max(1, len(r['ref'])) for r in rows)
    agg[(m[1], meth)].append((full, cut, norep, loop, ratio, nratio))
print('| model | system | n | chrF++ full | chrF++ first sentence | chrF++ before first repeated 4-gram | looping % | median hyp/ref chars | same, before repeat |')
print('|---|---|---|---|---|---|---|---|---|')
for k, v in sorted(agg.items()):
    print(f'| {k[0]} | {k[1]} | {len(v)} | ' + ' | '.join(f'{st.mean(x[i] for x in v):.1f}' for i in range(6)) + ' |')

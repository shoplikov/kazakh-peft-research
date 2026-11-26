#!/usr/bin/env python3
"""P1-A1 tokenizer fertility on parallel FLORES+ devtest (kaz_Cyrl, rus_Cyrl, eng_Latn).

For each pinned Qwen3 tokenizer: tokens per sentence and per whitespace word in each language, and the
ratio to English ("premium") = total tokens in the language / total tokens in English over the same
sentences, with a 95% bootstrap CI over sentences (1,000 resamples). Also checks whether the sizes share
one tokenizer (hash of the vocabulary and of the full tokenizer definition).

Writes counts and ratios only (results/analysis/p1-a1-fertility.json); FLORES+ text never leaves
data/eval/. No GPU needed. Fertility is context for cost, not a causal explanation of any score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import EVAL, RESULTS, load_models, read_jsonl  # noqa: E402

LANGS = ['kaz_Cyrl', 'rus_Cyrl', 'eng_Latn']
N_BOOT, SEED = 1000, 20261031


def sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def premium_ci(num: np.ndarray, den: np.ndarray, rng) -> tuple[float, float, float]:
    point = num.sum() / den.sum()
    idx = rng.integers(0, len(num), (N_BOOT, len(num)))
    boots = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=RESULTS / 'analysis' / 'p1-a1-fertility.json')
    args = parser.parse_args()
    from transformers import AutoTokenizer

    texts = {}
    for lang in LANGS:
        rows = sorted(read_jsonl(EVAL / 'flores' / f'devtest.{lang}.jsonl'), key=lambda r: r['id'])
        texts[lang] = [unicodedata.normalize('NFC', r['text']) for r in rows]
    sizes = {len(v) for v in texts.values()}
    if len(sizes) != 1:
        raise RuntimeError(f'FLORES+ languages are not parallel: {sizes}')
    n = sizes.pop()
    words = {lang: np.array([len(t.split()) for t in texts[lang]]) for lang in LANGS}

    out = {'corpus': 'FLORES+ devtest (openlanguagedata/flores_plus, pinned in data/eval/manifest.json)',
           'sentences': n, 'words': {lang: int(words[lang].sum()) for lang in LANGS},
           'bootstrap': {'resamples': N_BOOT, 'seed': SEED, 'unit': 'sentence'}, 'tokenizers': {}}
    for key, pin in load_models().items():
        if key.startswith('_'):
            continue
        tok = AutoTokenizer.from_pretrained(pin['model_id'], revision=pin['revision'])
        vocab = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
        counts = {lang: np.array([len(tok.encode(t, add_special_tokens=False)) for t in texts[lang]])
                  for lang in LANGS}
        rng = np.random.default_rng(SEED)
        entry = {'model_id': pin['model_id'], 'revision': pin['revision'], 'vocab_size': len(vocab),
                 'vocab_sha256': sha(json.dumps(vocab, ensure_ascii=False)),
                 'tokenizer_sha256': sha(tok.backend_tokenizer.to_str()), 'languages': {}}
        for lang in LANGS:
            c = counts[lang]
            point, lo, hi = premium_ci(c, counts['eng_Latn'], rng)
            entry['languages'][lang] = {
                'tokens': int(c.sum()), 'tokens_per_sentence': float(c.mean()),
                'tokens_per_word': float(c.sum() / words[lang].sum()),
                'chars_per_token': float(sum(len(t) for t in texts[lang]) / c.sum()),
                'premium_vs_eng': point, 'premium_ci95': [lo, hi]}
        out['tokenizers'][key] = entry
    out['shared_vocabulary'] = len({v['vocab_sha256'] for v in out['tokenizers'].values()}) == 1
    out['identical_tokenizer_definition'] = len({v['tokenizer_sha256'] for v in out['tokenizers'].values()}) == 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    for key, v in out['tokenizers'].items():
        print(key, {lang: (round(x['tokens_per_word'], 3), round(x['premium_vs_eng'], 3),
                           [round(y, 3) for y in x['premium_ci95']]) for lang, x in v['languages'].items()})
    print('shared vocabulary:', out['shared_vocabulary'], '| identical definition:',
          out['identical_tokenizer_definition'], '->', args.out)


if __name__ == '__main__':
    main()

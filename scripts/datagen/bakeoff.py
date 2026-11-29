#!/usr/bin/env python3
"""Paper 2 teacher bake-off (Decision Log 2026-11-29 "Paper 2 teacher and judge"; P2-D0).

One vLLM session per candidate:
  1. translation  greedy en->kk on the first N_FLORES sentences of FLORES+ *dev* (never devtest, which is
                  the Paper 1 / Paper 2 test set); chrF++ and chrF against the dev references.
  2. generation   generate.py prompts on a fixed passage file (100 passages), then filter.row_reason
                  (empty, length, loop, langid, analyzer); keep rate = kept / passages (parse failures count
                  as not kept).
  3. throughput   generated tokens per second of step 2 (batch, one g5.xlarge).
Selection rule (fixed before the runs): highest chrF++; within 1 point, higher keep rate; then throughput;
then a read of 10 generated rows per candidate.
FLORES+ is gated: translations are written only under data/raw/bakeoff/ (git-ignored); the summary has scores.
Writes results/bakeoff/<slug>.json.
Usage: python -I scripts/datagen/bakeoff.py MODEL PASSAGES.jsonl [--revision R] [--quantization Q]
       [--chat-kwargs '{"enable_thinking": false}'] [--max-model-len 8192]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, EVAL, ROOT, package_versions, read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402

N_FLORES = 200
FLORES_REPO = ('openlanguagedata/flores_plus', '286d1e920e5ad8cf3a5bbbb5baac111d13d082de')  # = fetch_eval.FLORES
TRANSLATE = 'Translate the following English text into Kazakh. Output only the translation.\n\n{src}'


def flores_dev(n: int = N_FLORES) -> list[tuple[str, str, str]]:
    """(id, English source, Kazakh reference) for the first n dev sentences, fetched into data/eval/flores/."""
    from fetch_eval import hub_file
    out = {}
    for lang in ('eng_Latn', 'kaz_Cyrl'):
        dest = EVAL / 'flores' / f'dev.{lang}.jsonl'
        if not dest.exists():
            dest.write_bytes(hub_file(FLORES_REPO[0], f'dev/{lang}.jsonl', FLORES_REPO[1]).read_bytes())
        out[lang] = read_jsonl(dest)
    eng, kaz = out['eng_Latn'], out['kaz_Cyrl']
    assert [r['id'] for r in eng] == [r['id'] for r in kaz]
    return [(str(e['id']), e['text'], k['text']) for e, k in zip(eng, kaz)][:n]


def clean_translation(text: str) -> str:
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    return text.split('\n\n')[0].strip() if text else ''


def slug(model: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '_', model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('passages', type=Path)
    ap.add_argument('--revision')
    ap.add_argument('--quantization')
    ap.add_argument('--max-model-len', type=int, default=8192)
    ap.add_argument('--gpu-mem', type=float, default=0.92)
    ap.add_argument('--llm-kwargs', default='{}',
                    help='extra vLLM LLM() arguments as JSON, e.g. {"enforce_eager": true, "limit_mm_per_prompt": {"image": 0}}')
    ap.add_argument('--chat-kwargs', default='{}')
    a = ap.parse_args()

    import generate as G
    from filter import row_reason
    from metrics import apertium_counts, chrf_from_stats, chrf_stats, glotlid_label
    from vllm import LLM, SamplingParams

    def accept_share(text):
        ok, total = apertium_counts(text)
        return ok / total if total else None

    kw = json.loads(a.chat_kwargs)
    llm = LLM(model=a.model, revision=a.revision, quantization=a.quantization, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, seed=G.GEN_SEED, **json.loads(a.llm_kwargs))
    raw = DATA / 'raw' / 'bakeoff' / slug(a.model)

    # 1. translation (greedy)
    fl = flores_dev()
    msgs = [[{'role': 'user', 'content': TRANSLATE.format(src=src)}] for _, src, _ in fl]
    outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=512), chat_template_kwargs=kw)
    hyps = [clean_translation(o.outputs[0].text) for o in outs]
    refs = [ref for _, _, ref in fl]
    write_jsonl(raw / 'flores_dev_en_kk.jsonl', [{'id': i, 'hyp': h} for (i, _, _), h in zip(fl, hyps)])
    s2, sig2 = chrf_stats(hyps, refs, 2)
    s0, sig0 = chrf_stats(hyps, refs, 0)
    tr_langid = Counter(glotlid_label(h) if h else 'empty' for h in hyps)

    # 2-3. grounded generation, filter, throughput
    passages = read_jsonl(a.passages)
    tasks = G.pick_tasks(len(passages))
    gmsgs = [G.build_messages(p['text'], t, False) for p, t in zip(passages, tasks)]
    sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=1024, seed=G.GEN_SEED)
    t0 = time.time()
    gouts = llm.chat(gmsgs, sp, chat_template_kwargs=kw)
    secs = time.time() - t0
    gen_tokens = sum(len(o.outputs[0].token_ids) for o in gouts)
    rows, reasons = [], Counter()
    for p, t, o in zip(passages, tasks, gouts):
        g = G.parse(o.outputs[0].text, False)
        if g is None:
            reasons['parse'] += 1
            continue
        row = G.to_row(p, t, g, False)
        r = row_reason(row, glotlid_label, accept_share)
        row['reject'] = r
        rows.append(row)
        reasons[r or 'kept'] += 1
    write_jsonl(raw / 'generated.jsonl', rows)

    out = ROOT / 'results' / 'bakeoff' / f'{slug(a.model)}.json'
    write_json(out, {
        'model': a.model, 'revision': a.revision, 'quantization': a.quantization, 'chat_kwargs': kw,
        'max_model_len': a.max_model_len, 'gpu_mem': a.gpu_mem, 'llm_kwargs': json.loads(a.llm_kwargs), 'prompt_version': G.PROMPT_VERSION,
        'translation': {'set': 'flores_plus dev eng_Latn->kaz_Cyrl', 'revision': FLORES_REPO[1], 'n': len(fl),
                        'chrf_pp': chrf_from_stats(s2, 2), 'chrf': chrf_from_stats(s0, 0),
                        'signature_chrf_pp': sig2, 'signature_chrf': sig0, 'hyp_langid': dict(tr_langid)},
        'generation': {'passages': len(passages), 'passages_sha256': sha256_file(a.passages),
                       'reasons': dict(reasons), 'keep_rate': reasons['kept'] / len(passages),
                       'seconds': round(secs, 1), 'generated_tokens': gen_tokens,
                       'tokens_per_second': round(gen_tokens / secs, 1)},
        'packages': {**package_versions(), 'vllm': __import__('vllm').__version__},
    })
    print(json.dumps({'chrf_pp': chrf_from_stats(s2, 2), 'keep_rate': reasons['kept'] / len(passages),
                      'tok_s': round(gen_tokens / secs, 1), 'reasons': dict(reasons)}))


if __name__ == '__main__':
    main()

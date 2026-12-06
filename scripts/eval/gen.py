"""Greedy generation through the chat template (thinking off, no system prompt).

Sets: FLORES+ devtest en->kk and kk->en (<= 256 new tokens), held-out instructions (<= 512),
Language Confusion Benchmark monolingual en/ru prompts (<= 256), and for Paper 2 the native Kazakh prompt set
(data/eval/native_prompts.jsonl from generate.py --prompts-only; no reference; <= 512). The translation instruction below
is fixed before any run and quoted verbatim in the paper's repository; it is the same for every model.
FLORES+ sources and outputs stay in results/ (git-ignored).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import EVAL, PROCESSED, chat_prompt, read_jsonl, user_turn  # noqa: E402

TRANSLATE = {
    'en-kk': 'Translate the following English text into Kazakh. Output only the translation.\n\n{src}',
    'kk-en': 'Translate the following Kazakh text into English. Output only the translation.\n\n{src}',
}
MAX_NEW = {'flores_en_kk': 256, 'flores_kk_en': 256, 'heldout': 512, 'lcb': 256, 'native': 512}
GEN_SETS = tuple(MAX_NEW)
P1_GEN_SETS = ('flores_en_kk', 'flores_kk_en', 'heldout', 'lcb')  # the Paper 1 protocol; 'native' is Paper 2 only
NATIVE_PROMPTS = EVAL / 'native_prompts.jsonl'


def load_set(name: str, limit: int | None = None) -> list[dict]:
    """Items with 'id', 'user' (the user turn) and, where one exists, 'ref'."""
    if name in ('flores_en_kk', 'flores_kk_en'):
        eng = read_jsonl(EVAL / 'flores' / 'devtest.eng_Latn.jsonl')
        kaz = read_jsonl(EVAL / 'flores' / 'devtest.kaz_Cyrl.jsonl')
        assert [r['id'] for r in eng] == [r['id'] for r in kaz]
        src, ref, key = (eng, kaz, 'en-kk') if name == 'flores_en_kk' else (kaz, eng, 'kk-en')
        items = [{'id': str(s['id']), 'user': TRANSLATE[key].format(src=s['text']), 'ref': r['text']}
                 for s, r in zip(src, ref)]
    elif name == 'heldout':
        items = [{'id': r['id'], 'user': user_turn(r), 'ref': r['output'].strip()}
                 for r in read_jsonl(PROCESSED / 'test.jsonl')]
    elif name == 'lcb':
        items = [{'id': r['id'], 'user': r['prompt'], 'source': r['source'], 'language': r['language']}
                 for r in read_jsonl(EVAL / 'lcb_mono.jsonl')]
    elif name == 'native':
        items = [{'id': r['id'], 'user': user_turn(r), 'task': r.get('task', '')} for r in read_jsonl(NATIVE_PROMPTS)]
    else:
        raise ValueError(name)
    return items[:limit] if limit else items


def stop_ids(tokenizer) -> list[int]:
    ids = {tokenizer.eos_token_id}
    for tok in ('<|im_end|>', '<|endoftext|>'):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid != tokenizer.unk_token_id:
            ids.add(tid)
    return sorted(i for i in ids if i is not None)


# Decoding settings. 'greedy' is the registered protocol. 'card' is the sampling the Qwen3 model card suggests
# for non-thinking mode (temperature 0.7, top-p 0.8, top-k 20), with one fixed sampling seed; exploratory
# robustness check (vault: Decision Log 2026-12-06 "Decoding check").
DECODE = {'greedy': {'do_sample': False, 'temperature': None, 'top_p': None, 'top_k': None},
          'card': {'do_sample': True, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20}}
DECODE_SEED = 20261206


def decode_kwargs(decode: str) -> dict:
    if decode not in DECODE:
        raise ValueError(f'decode must be one of {sorted(DECODE)}')
    return dict(DECODE[decode])


def generate(model, tokenizer, users: list[str], max_new_tokens: int, batch_size: int = 32,
             decode: str = 'greedy') -> list[dict]:
    """Decoding with left padding (greedy unless `decode` says otherwise). Returns text, new-token count and
    whether a stop token ended it."""
    import torch
    from transformers import GenerationConfig
    stops = stop_ids(tokenizer)
    config = GenerationConfig(max_new_tokens=max_new_tokens, eos_token_id=stops,
                              pad_token_id=tokenizer.pad_token_id, **decode_kwargs(decode))
    if decode != 'greedy':
        torch.manual_seed(DECODE_SEED)
    prompts = [chat_prompt(tokenizer, u) for u in users]
    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -len(encoded[i]))
    out: list[dict | None] = [None] * len(prompts)
    device = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            width = max(len(encoded[i]) for i in batch)
            input_ids = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, i in enumerate(batch):
                n = len(encoded[i])
                input_ids[row, width - n:] = torch.tensor(encoded[i])
                mask[row, width - n:] = 1
            gen = model.generate(input_ids=input_ids.to(device), attention_mask=mask.to(device),
                                 generation_config=config)
            for row, i in enumerate(batch):
                new = gen[row, width:].tolist()
                stopped = next((k for k, t in enumerate(new) if t in stops), None)
                body = new if stopped is None else new[:stopped]
                out[i] = {'text': tokenizer.decode(body, skip_special_tokens=True).strip(),
                          'new_tokens': len(body), 'finished': stopped is not None}
    return out


def run_set(model, tokenizer, name: str, limit: int | None = None, batch_size: int = 32,
            decode: str = 'greedy') -> list[dict]:
    items = load_set(name, limit)
    gens = generate(model, tokenizer, [it['user'] for it in items], MAX_NEW[name], batch_size, decode)
    rows = []
    for it, g in zip(items, gens):
        row = {k: v for k, v in it.items() if k != 'user'}
        row.update(hyp=g['text'], new_tokens=g['new_tokens'], finished=g['finished'])
        rows.append(row)
    return rows

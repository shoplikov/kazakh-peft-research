#!/usr/bin/env python3
"""Paper 2: Russian/English replay pool (Decision Log 2026-11-29 "Paper 2 replay data").

Sources (human-written, Apache-2.0):
  aya_dataset  CohereLabs/aya_dataset train, language_code rus / eng (inputs -> instruction, targets -> output)
  oasst2       OpenAssistant/oasst2 train + validation: first-turn prompter messages (parent_id null, not deleted,
               review_result true, not synthetic) in ru / en, with their rank-0 assistant reply
The pool is token-balanced: ru and en rows are drawn alternately (seeded order) keeping their token totals
equal while both last; when one language runs out the other fills up to HEADROOM x the replay target.
Tokens are counted as mix.py counts them. filter.py runs afterwards (length, loop, langid, dedup, contamination); mix.py draws the
replay share from the filtered pool, and the same replay rows go into T+R and N+R.
Writes data/p2/pools/replay_raw.jsonl and replay_raw.manifest.json.
Usage: python -I scripts/datagen/replay_pool.py
"""
from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, sha256_file, write_json, write_jsonl  # noqa: E402

AYA = ('CohereLabs/aya_dataset', 'f9ea04583f02a8f86404ff6c58bf75fe637df8a2', 'data/train-00000-of-00001.parquet')
OASST = ('OpenAssistant/oasst2', '179dd21fc55192153d94adb0e0ce8f69e222bf75',
         'data/train-00000-of-00001-88ba0162028a73fc.parquet', 'data/validation-00000-of-00001-1deeef95c3248fe0.parquet')
HEADROOM = 1.2  # pool tokens = HEADROOM x replay target (20% of the budget), so filtering leaves enough
SEED = 20261129
AYA_LANG = {'rus': 'ru', 'eng': 'en'}


def aya_rows(records: list[dict]) -> list[dict]:
    out = []
    for i, r in enumerate(records):
        lang = AYA_LANG.get(r.get('language_code'))
        if lang and (r.get('inputs') or '').strip() and (r.get('targets') or '').strip():
            out.append({'id': f'aya-{i}', 'instruction': r['inputs'].strip(), 'input': '',
                        'output': r['targets'].strip(), 'lang': lang, 'source': 'aya_dataset'})
    return out


def oasst_rows(records: list[dict]) -> list[dict]:
    prompts = {r['message_id']: r for r in records
               if r['role'] == 'prompter' and r['parent_id'] is None and r['lang'] in ('ru', 'en')
               and not r['deleted'] and r['review_result'] and not r.get('synthetic')}
    best = {}
    for r in records:
        if (r['role'] == 'assistant' and r['parent_id'] in prompts and not r['deleted']
                and r.get('rank') == 0 and not r.get('synthetic')):
            best[r['parent_id']] = r
    out = []
    for pid, reply in sorted(best.items()):
        p = prompts[pid]
        out.append({'id': f'oasst2-{pid}', 'instruction': p['text'].strip(), 'input': '',
                    'output': reply['text'].strip(), 'lang': p['lang'], 'source': 'oasst2'})
    return out


def balance(rows: list[dict], count, target: int, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    queues = {}
    for lang in ('ru', 'en'):
        v = sorted((r for r in rows if r['lang'] == lang), key=lambda r: r['id'])
        rng.shuffle(v)
        queues[lang] = v
    out, tok, total = [], {'ru': 0, 'en': 0}, 0
    while total < target and (queues['ru'] or queues['en']):
        live = [lang for lang in ('ru', 'en') if queues[lang]]
        lang = min(live, key=lambda x: tok[x])  # the language with fewer tokens so far
        r = queues[lang].pop(0)
        n = count(r)
        out.append(r)
        tok[lang] += n
        total += n
    return sorted(out, key=lambda r: r['id'])


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    tables = {}
    for name, (repo, rev, *files) in (('aya', AYA), ('oasst2', OASST)):
        tables[name] = [rec for f in files for rec in
                        pq.read_table(hf_hub_download(repo, f, repo_type='dataset', revision=rev)).to_pylist()]
    rows = aya_rows(tables['aya']) + oasst_rows(tables['oasst2'])
    before = Counter((r['source'], r['lang']) for r in rows)
    from mix import BUDGET, qwen_counter
    count, pin = qwen_counter()
    target = round(HEADROOM * 0.2 * BUDGET)
    pool = balance(rows, count, target)
    tokens = Counter()
    for r in pool:
        tokens[r['lang']] += count(r)
    out = DATA / 'p2' / 'pools' / 'replay_raw.jsonl'
    write_jsonl(out, pool)
    write_json(out.with_name('replay_raw.manifest.json'), {
        'sources': {'aya_dataset': {'repo': AYA[0], 'revision': AYA[1], 'file': AYA[2]},
                    'oasst2': {'repo': OASST[0], 'revision': OASST[1], 'files': list(OASST[2:])}},
        'seed': SEED, 'headroom': HEADROOM, 'token_target': target, 'tokens_by_lang': dict(tokens),
        'tokens_total': sum(tokens.values()), 'tokenizer': pin, 'candidates': {f'{s}/{lang}': n for (s, lang), n in sorted(before.items())},
        'rows': len(pool), 'rows_by_lang': dict(Counter(r['lang'] for r in pool)),
        'rows_by_source_lang': {f'{s}/{lang}': n for (s, lang), n in
                                sorted(Counter((r['source'], r['lang']) for r in pool).items())},
        'output_sha256': sha256_file(out)})
    print(dict(before), len(pool))


if __name__ == '__main__':
    main()

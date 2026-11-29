#!/usr/bin/env python3
"""Paper 2: teacher-generated, passage-grounded Kazakh instruction rows (vLLM, offline batch).

Input: passages JSONL {"id", "text", "source", "url"?} of native Kazakh text (already language-filtered).
For each passage one task type is drawn (seeded) and the teacher is asked, in Kazakh, for one JSON object
{"instruction": ..., "output": ...} answerable from the passage. With --prompts-only the teacher writes only
an instruction (native prompt set for evaluation; no reference answer is kept).

Output rows: {"id", "instruction", "input", "output", "lang": "kk", "source", "task", "passage_id"}.
For grounded tasks that need the passage (summary, rewrite), the passage goes into "input"; for qa and explain
the instruction must stand alone, so the passage is not shown to the student.
Usage: python -I scripts/datagen/generate.py MODEL PASSAGES.jsonl OUT.jsonl [--quantization awq] [--prompts-only]
Prompts are versioned in this file; the run writes OUT.gen.json with model, revision, sampling and counts.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402

PROMPT_VERSION = 'p2-gen-v1'
GEN_SEED = 20261129
TASKS = {  # task: (share, passage shown to the student?, instruction to the teacher)
    'qa': (0.40, False,
           'Мәтін бойынша бір нақты сұрақ құрастыр. Сұрақ мәтінді көрмеген адамға түсінікті, өз алдына тұратын болсын. '
           'Содан кейін сол сұраққа мәтінге сүйеніп толық, дұрыс жауап жаз.'),
    'explain': (0.20, False,
                'Мәтіндегі бір ұғымды немесе құбылысты түсіндіруді сұрайтын нұсқау жаз (мысалы, «... деген не және ол неге маңызды?»). '
                'Содан кейін мәтінге сүйеніп, қарапайым тілмен түсіндірме жаз.'),
    'summary': (0.20, True,
                'Мәтінді қысқаша мазмұндауды сұрайтын нұсқау жаз. Жауап ретінде мәтіннің 3–5 сөйлемнен тұратын қысқаша мазмұнын жаз.'),
    'rewrite': (0.20, True,
                'Мәтінді басқа стильде (мысалы, оқушыға арналған қарапайым тілде немесе ресми хат түрінде) қайта жазуды сұрайтын нұсқау жаз. '
                'Жауап ретінде сол қайта жазылған мәтінді бер.'),
}
SYSTEM = ('Сен қазақ тілінде сауатты жазатын көмекшісің. Тек қазақ тілінде (кирилл әліпбиімен) жаз. '
          'Мәтінде жоқ фактілерді қоспа.')
FORMAT = ('Жауапты тек бір JSON нысаны түрінде қайтар: {"instruction": "...", "output": "..."}. '
          'Басқа ештеңе жазба.')
FORMAT_PROMPT_ONLY = 'Тек нұсқаудың өзін бір JSON нысаны түрінде қайтар: {"instruction": "..."}. Жауап жазба.'
MAX_PASSAGE_CHARS = 3000


def pick_tasks(n: int, seed: int = GEN_SEED) -> list[str]:
    rng = random.Random(seed)
    names, weights = zip(*((k, v[0]) for k, v in TASKS.items()))
    return rng.choices(names, weights=weights, k=n)


def build_messages(passage: str, task: str, prompts_only: bool) -> list[dict]:
    body = (f'Мәтін:\n"""\n{passage[:MAX_PASSAGE_CHARS]}\n"""\n\nТапсырма: {TASKS[task][2]}\n\n'
            f'{FORMAT_PROMPT_ONLY if prompts_only else FORMAT}')
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': body}]


_JSON = re.compile(r'\{.*\}', re.S)


def parse(text: str, prompts_only: bool) -> dict | None:
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S)
    m = _JSON.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    instr = str(obj.get('instruction', '')).strip()
    out = str(obj.get('output', '')).strip()
    if not instr or (not prompts_only and not out):
        return None
    return {'instruction': instr, 'output': out}


def to_row(p: dict, task: str, gen: dict, prompts_only: bool) -> dict:
    shown = TASKS[task][1]
    return {'id': f"gen-{p['id']}-{task}", 'instruction': gen['instruction'],
            'input': p['text'][:MAX_PASSAGE_CHARS] if shown else '',
            'output': '' if prompts_only else gen['output'], 'lang': 'kk', 'source': p.get('source', ''),
            'task': task, 'passage_id': p['id']}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('passages', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--revision')
    ap.add_argument('--quantization', help='e.g. awq, gptq, fp8 (vLLM)')
    ap.add_argument('--max-model-len', type=int, default=8192)
    ap.add_argument('--gpu-mem', type=float, default=0.92)
    ap.add_argument('--prompts-only', action='store_true')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--llm-kwargs', default='{}',
                    help='extra vLLM LLM() arguments as JSON, e.g. {"enforce_eager": true, "limit_mm_per_prompt": {"image": 0}}')
    ap.add_argument('--chat-kwargs', default='{}', help='JSON for the chat template, e.g. {"enable_thinking": false}')
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    passages = read_jsonl(a.passages)[:a.limit] if a.limit else read_jsonl(a.passages)
    tasks = pick_tasks(len(passages))
    if a.prompts_only:
        tasks = [t if t in ('qa', 'explain') else 'qa' for t in tasks]
    llm = LLM(model=a.model, revision=a.revision, quantization=a.quantization, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, seed=GEN_SEED, **json.loads(a.llm_kwargs))
    sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=1024, seed=GEN_SEED)
    msgs = [build_messages(p['text'], t, a.prompts_only) for p, t in zip(passages, tasks)]
    outs = llm.chat(msgs, sp, chat_template_kwargs=json.loads(a.chat_kwargs))
    rows, fails = [], Counter()
    for p, t, o in zip(passages, tasks, outs):
        g = parse(o.outputs[0].text, a.prompts_only)
        if g is None:
            fails[t] += 1
            continue
        rows.append(to_row(p, t, g, a.prompts_only))
    write_jsonl(a.out, rows)
    write_json(a.out.with_suffix('.gen.json'), {
        'model': a.model, 'revision': a.revision, 'quantization': a.quantization, 'prompt_version': PROMPT_VERSION,
        'sampling': {'temperature': 0.7, 'top_p': 0.9, 'max_tokens': 1024, 'seed': GEN_SEED},
        'chat_kwargs': json.loads(a.chat_kwargs), 'llm_kwargs': json.loads(a.llm_kwargs), 'max_model_len': a.max_model_len,
        'prompts_only': a.prompts_only,
        'passages': len(passages), 'passages_sha256': sha256_file(a.passages), 'rows': len(rows),
        'parse_failures': dict(fails), 'tasks': dict(Counter(r['task'] for r in rows)),
        'output_sha256': sha256_file(a.out)})
    print(len(rows), 'rows;', dict(fails), 'parse failures')


if __name__ == '__main__':
    main()

"""Multiple-choice evaluation: KazMMLU-kk (own implementation) and Belebele (lm-evaluation-harness).

KazMMLU follows the KazMMLU paper's Kazakh prompt (Togmanov et al., ACL 2025, Fig. 10): 0-shot,
scored by the next-token log-probability of the option letters after "Жауап:". Only non-empty options
are shown and scored (7,263 of 9,870 test items have four options). The paper names only one subject
in Kazakh ("Заң"); the other subject names below are our translation (an adaptation, stated as such).
No chat template is used for either benchmark, matching lm-evaluation-harness's Belebele default;
the choice is fixed for every model and run.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import EVAL, read_jsonl  # noqa: E402

LETTERS = 'ABCDE'
SUBJECT_KK = {
    'Biology': 'Биология', 'Chemistry': 'Химия', 'Geography': 'География', 'Informatics': 'Информатика',
    'Kazakh History': 'Қазақстан тарихы', 'Kazakh Language': 'Қазақ тілі',
    'Kazakh Literature': 'Қазақ әдебиеті', 'Law': 'Заң', 'Math': 'Математика', 'Physics': 'Физика',
    'Reading Literacy': 'Оқу сауаттылығы', 'World History': 'Дүниежүзі тарихы',
}
BELEBELE_TASKS = {'kk': 'belebele_kaz_Cyrl', 'ru': 'belebele_rus_Cyrl', 'en': 'belebele_eng_Latn'}


def kazmmlu_prompt(item: dict) -> tuple[str, str]:
    """Return (prompt, letters shown). The prompt ends with 'Жауап:'; the scored token is ' X'."""
    subject = SUBJECT_KK[item['subject']]
    lines = [f'Бұл Орта Мектеп деңгейіне арналған {subject} сұрағы. Дұрыс деп есептелетін бір жауапты таңдаңыз!',
             '', f"Сұрақ: {item['question'].strip()}"]
    shown = ''
    for letter, option in zip(LETTERS, item['options']):
        if option.strip():
            lines.append(f'{letter}. {option.strip()}')
            shown += letter
    lines.append('Жауап:')
    return '\n'.join(lines), shown


def letter_token_ids(tokenizer) -> dict[str, int]:
    ids = {}
    for letter in LETTERS:
        enc = tokenizer.encode(' ' + letter, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"' {letter}' is not a single token: {enc}")
        ids[letter] = enc[0]
    return ids


def eval_kazmmlu(model, tokenizer, limit: int | None = None, batch_size: int = 16) -> tuple[dict, list[dict]]:
    import torch
    items = read_jsonl(EVAL / 'kazmmlu_kk.jsonl')
    if limit:
        items = items[:limit]
    ids = letter_token_ids(tokenizer)
    prompts = [kazmmlu_prompt(it) for it in items]
    encoded = [tokenizer.encode(p, add_special_tokens=False) for p, _ in prompts]
    order = sorted(range(len(items)), key=lambda i: -len(encoded[i]))
    pad = tokenizer.pad_token_id
    preds: list[dict | None] = [None] * len(items)
    device = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            width = max(len(encoded[i]) for i in batch)
            input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, i in enumerate(batch):  # right padding; read logits at the last real token
                input_ids[row, :len(encoded[i])] = torch.tensor(encoded[i])
                mask[row, :len(encoded[i])] = 1
            logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
            last = mask.sum(1) - 1
            logprobs = torch.log_softmax(logits[torch.arange(len(batch)), last.to(device)].float(), dim=-1)
            for row, i in enumerate(batch):
                shown = prompts[i][1]
                scores = {c: logprobs[row, ids[c]].item() for c in shown}
                pred = max(shown, key=lambda c: scores[c])
                item = items[i]
                preds[i] = {'id': item['id'], 'subject': item['subject'], 'n_options': len(shown),
                            'answer': item['answer'], 'pred': pred, 'correct': int(pred == item['answer']),
                            'logprobs': {c: round(v, 4) for c, v in scores.items()}}
    by_subject: dict[str, list[int]] = {}
    for p in preds:
        by_subject.setdefault(p['subject'], []).append(p['correct'])
    summary = {'acc': sum(p['correct'] for p in preds) / len(preds), 'items': len(preds),
               'acc_by_subject': {s: sum(v) / len(v) for s, v in sorted(by_subject.items())},
               'acc_macro_subject': sum(sum(v) / len(v) for v in by_subject.values()) / len(by_subject),
               'protocol': '0-shot, Kazakh prompt (KazMMLU Fig. 10), next-token log-prob of " A".." E" '
                           'over non-empty options, no chat template'}
    return summary, preds


def eval_belebele(model, tokenizer, langs=('kk', 'ru', 'en'), limit: int | None = None,
                  batch_size: int = 16) -> tuple[dict, dict[str, list[dict]]]:
    import lm_eval
    from importlib.metadata import version as _version
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    tasks = [BELEBELE_TASKS[lang] for lang in langs]
    out = lm_eval.simple_evaluate(model=lm, tasks=tasks, limit=limit, log_samples=True,
                                  random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
                                  fewshot_random_seed=1234)
    summary, items = {}, {}
    for lang, task in zip(langs, tasks):
        samples = sorted(out['samples'][task], key=lambda s: s['doc_id'])
        rows = []
        for s in samples:
            scores = [r[0] for r in s['filtered_resps']]
            rows.append({'id': s['doc_id'], 'target': s['target'], 'pred': scores.index(max(scores)),
                         'correct': int(s['acc'])})
        items[lang] = rows
        res = out['results'][task]
        summary[lang] = {'acc': res['acc,none'], 'items': len(rows), 'task': task,
                         'n_shot': out.get('n-shot', {}).get(task), 'lm_eval_version': _version('lm_eval')}
        if limit is None and len(rows) != 900:
            raise RuntimeError(f'{task}: expected 900 items, got {len(rows)}')
    return summary, items

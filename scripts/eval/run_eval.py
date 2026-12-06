#!/usr/bin/env python3
"""Evaluate one trained run or one untuned base on the Paper 1 suite; fill run_record.json `metrics`.

    python scripts/eval/run_eval.py --run p1-0.6b-lora-r16-lr2e-4-s1
    python scripts/eval/run_eval.py --base 0.6b [--quant4] [--tag rerun]

Per-item predictions go to results/<run_id>/predictions/<set>.jsonl (git-ignored; FLORES+ outputs
must never leave results/). Changes versus the untuned model, with paired bootstrap CIs, are computed
by scripts/compare_runs.py from these files. --limit is for smoke tests only and marks the record.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import (EVAL, RESULTS, eval_manifest_sha256, git_commit, hardware, package_versions,  # noqa: E402
                    read_jsonl, write_json, write_jsonl)
import gen as G  # noqa: E402
import mc  # noqa: E402
import metrics as M  # noqa: E402

ALL_TASKS = ('kazmmlu', 'belebele') + G.GEN_SETS + ('kazmmlu_chat',)  # kazmmlu_chat: exploratory
DEFAULT_TASKS = ('kazmmlu', 'belebele') + G.P1_GEN_SETS  # Paper 2 runs add native with --tasks


def reference_apertium() -> dict:
    """Acceptance rate on the FLORES+ devtest Kazakh references (the denominator for P5); cached."""
    path = RESULTS / 'reference' / 'apertium_flores_kk_refs.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    acc = tot = 0
    for r in read_jsonl(EVAL / 'flores' / 'devtest.kaz_Cyrl.jsonl'):
        a, t = M.apertium_counts(r['text'])
        acc, tot = acc + a, tot + t
    out = {'accepted': acc, 'tokens': tot, 'rate': acc / tot, 'analyzer_sha256': None}
    manifest = json.loads((EVAL / 'manifest.json').read_text(encoding='utf-8'))
    out['analyzer_sha256'] = manifest['tools']['apertium_kaz']['analyzer_sha256']
    write_json(path, out)
    return out


def score_generation(name: str, rows: list[dict]) -> dict:
    n = len(rows)
    res = {'items': n,
           'truncated_rate': sum(not r['finished'] for r in rows) / n,
           'empty_rate': sum(not r['hyp'].strip() for r in rows) / n,
           'mean_new_tokens': sum(r['new_tokens'] for r in rows) / n}
    if 'ref' in rows[0]:
        hyps, refs = [r['hyp'] for r in rows], [r['ref'] for r in rows]
        for wo, key in ((2, 'chrfpp'), (0, 'chrf')):
            stats, sig = M.chrf_stats(hyps, refs, wo)
            res[key] = M.chrf_from_stats(stats, wo)
            res[f'{key}_signature'] = sig
    if name in ('flores_en_kk', 'heldout', 'native'):  # Kazakh outputs: fidelity and morphology
        for r in rows:
            r['glotlid'] = M.glotlid_label(r['hyp'])
            r['kk_letter'] = int(M.has_kazakh_letter(r['hyp']))
            r['apertium'] = list(M.apertium_counts(r['hyp']))
        res['fidelity_kaz_Cyrl'] = sum(r['glotlid'] == 'kaz_Cyrl' for r in rows) / n
        res['kazakh_letter_rate'] = sum(r['kk_letter'] for r in rows) / n
        acc = sum(r['apertium'][0] for r in rows)
        tot = sum(r['apertium'][1] for r in rows)
        res['apertium_accepted'], res['apertium_tokens'] = acc, tot
        res['apertium_rate'] = acc / tot if tot else None
    if name == 'lcb':
        for r in rows:
            r['pass'] = M.lcb_line_pass(r['hyp'], r['language'])
        res.update(M.lcb_lpr(rows))
    return res


def make_record(args, info: dict) -> tuple[str, Path, dict]:
    if args.run:
        run_id = args.run
        out_dir = args.out_root / run_id
        record = json.loads((out_dir / 'run_record.json').read_text(encoding='utf-8'))
        return run_id, out_dir, record
    run_id = f"p1-{args.base}-{info['method']}" + (f'-{args.tag}' if args.tag else '')
    out_dir = args.out_root / run_id
    existing = out_dir / 'run_record.json'
    if existing.exists() and not args.limit:  # re-scoring some tasks keeps the other tasks' metrics
        return run_id, out_dir, json.loads(existing.read_text(encoding='utf-8'))
    manifest = json.loads((RESULTS.parent / 'data' / 'manifest.json').read_text(encoding='utf-8'))
    record = {'run_id': run_id, 'seed': None, 'model_id': info['model_id'], 'model_key': args.base,
              'base_revision': info['base_revision'], 'dataset_revision': manifest, 'method': info['method'],
              'rank': None, 'alpha': None, 'lr': None, 'trainable_params': 0, 'total_params': None,
              'train_tokens': 0, 'walltime_s': 0.0, 'gpu_hours': 0.0, 'gpu_peak_allocated_gb': None,
              'gpu_peak_reserved_gb': None, 'tokens_per_s': None, 'metrics': {}, 'status': 'untuned'}
    return run_id, out_dir, record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument('--run', help='trained run id under results/')
    who.add_argument('--base', help='untuned model key from configs/models.yaml')
    parser.add_argument('--quant4', action='store_true', help='untuned base loaded in 4-bit NF4')
    parser.add_argument('--tag', default='', help='suffix for an untuned run id, e.g. rerun')
    parser.add_argument('--tasks', default=','.join(DEFAULT_TASKS))
    parser.add_argument('--limit', type=int, default=None, help='smoke tests only')
    parser.add_argument('--mc-batch', type=int, default=16, help='KazMMLU batch')
    parser.add_argument('--belebele-batch', type=int, default=4,
                        help='Belebele batch (float32 logits over the full sequence need memory)')
    parser.add_argument('--gen-batch', type=int, default=32)
    parser.add_argument('--out-root', type=Path, default=RESULTS)
    parser.add_argument('--force', action='store_true', help='re-run tasks already in the record')
    parser.add_argument('--decode', default='greedy', choices=sorted(G.DECODE),
                        help="generation tasks only; anything but greedy is stored as '<task>@<decode>' (exploratory)")
    args = parser.parse_args()
    tasks = [t for t in args.tasks.split(',') if t]
    unknown = set(tasks) - set(ALL_TASKS)
    if unknown:
        parser.error(f'unknown tasks: {sorted(unknown)}')

    import torch
    from model_io import load_for_eval
    model, tokenizer, info = load_for_eval(args.run, args.base, args.quant4, args.out_root)
    run_id, out_dir, record = make_record(args, info)
    pred_dir = out_dir / 'predictions'
    metrics = record.get('metrics') or {}
    if args.limit:
        metrics = {}
    if record.get('total_params') is None:
        record['total_params'] = sum(p.numel() for p in model.parameters())
    torch.cuda.reset_peak_memory_stats()
    timing = {}

    suffix = '' if args.decode == 'greedy' else f'@{args.decode}'
    if suffix and any(t not in G.GEN_SETS for t in tasks):
        parser.error('--decode applies to generation tasks only; name them with --tasks')
    for task in tasks:
        if task + suffix in metrics and not args.force and not args.limit:
            print(f'[skip] {task}{suffix} already scored')
            continue
        t0 = time.time()
        if task == 'kazmmlu':
            summary, items = mc.eval_kazmmlu(model, tokenizer, args.limit, args.mc_batch)
            write_jsonl(pred_dir / 'kazmmlu.jsonl', items)
            metrics['kazmmlu'] = summary
        elif task == 'kazmmlu_chat':
            summary, items = mc.eval_kazmmlu(model, tokenizer, args.limit, args.mc_batch, chat=True)
            write_jsonl(pred_dir / 'kazmmlu_chat.jsonl', items)
            metrics['kazmmlu_chat'] = summary
        elif task == 'belebele':
            summary, items = mc.eval_belebele(model, tokenizer, limit=args.limit, batch_size=args.belebele_batch)
            for lang, rows in items.items():
                write_jsonl(pred_dir / f'belebele_{lang}.jsonl', rows)
                metrics[f'belebele_{lang}'] = summary[lang]
        else:
            rows = G.run_set(model, tokenizer, task, args.limit, args.gen_batch, args.decode)
            key = task + suffix
            metrics[key] = score_generation(task, rows)
            metrics[key]['max_new_tokens'] = G.MAX_NEW[task]
            if suffix:
                metrics[key]['decode'] = {**G.decode_kwargs(args.decode), 'seed': G.DECODE_SEED}
            write_jsonl(pred_dir / f'{key}.jsonl', rows)
        timing[task + suffix] = round(time.time() - t0, 1)
        print(f'[done] {task}{suffix} in {timing[task + suffix]}s: '
              + json.dumps({k: v for k, v in metrics.get(task + suffix, metrics.get('belebele_kk', {})).items()
                            if isinstance(v, (int, float))}, ensure_ascii=False))

    if 'flores_en_kk' in metrics and 'heldout' in metrics:
        ref = reference_apertium()
        acc = metrics['flores_en_kk']['apertium_accepted'] + metrics['heldout']['apertium_accepted']
        tot = metrics['flores_en_kk']['apertium_tokens'] + metrics['heldout']['apertium_tokens']
        metrics['apertium'] = {'rate': acc / tot if tot else None, 'reference_rate': ref['rate'],
                               'relative': (acc / tot) / ref['rate'] if tot else None,
                               'scope': 'FLORES+ en->kk outputs and held-out answers, token micro average'}
    if suffix and f'flores_en_kk{suffix}' in metrics and f'heldout{suffix}' in metrics:
        ref = reference_apertium()
        a, b = metrics[f'flores_en_kk{suffix}'], metrics[f'heldout{suffix}']
        acc, tot = a['apertium_accepted'] + b['apertium_accepted'], a['apertium_tokens'] + b['apertium_tokens']
        metrics[f'apertium{suffix}'] = {'rate': acc / tot if tot else None, 'reference_rate': ref['rate'],
                                        'relative': (acc / tot) / ref['rate'] if tot else None}
    gens = [metrics[s] for s in G.P1_GEN_SETS if s in metrics]  # Paper 1 definition, so P1 and P2 compare
    if gens:
        n = sum(g['items'] for g in gens)
        metrics['truncation'] = {'rate': sum(g['truncated_rate'] * g['items'] for g in gens) / n, 'items': n}

    record['metrics'] = metrics
    record['eval'] = {'timing_s': {**(record.get('eval') or {}).get('timing_s', {}), **timing},
                      'gpu_peak_allocated_gb': round(torch.cuda.max_memory_allocated() / 2**30, 3),
                      'limit': args.limit, 'git_commit': git_commit(), 'hardware': hardware(),
                      'package_versions': package_versions(), 'eval_manifest_sha256': eval_manifest_sha256(),
                      'translation_prompts': G.TRANSLATE, 'decoding': 'greedy, chat template, thinking off, '
                      'no system prompt'}
    for key in ('git_commit', 'package_versions', 'hardware', 'eval_manifest_sha256'):
        record.setdefault(key, record['eval'][key])
    if args.limit:
        record['smoke'] = True
    record['status'] = 'evaluated' if not args.limit else 'smoke-evaluated'
    write_json(out_dir / 'run_record.json', record)
    print(f'wrote {out_dir / "run_record.json"}')


if __name__ == '__main__':
    main()

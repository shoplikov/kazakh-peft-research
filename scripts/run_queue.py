#!/usr/bin/env python3
"""Run queue for the Paper 1 grid (vault: 4 Experiments/P1-M1, P1-R1, P1-S1).

Phases, in order:
  lrpick  0.6B, seed 1, every method x configs/lr_grid.yaml; choose by validation loss, end-of-grid
          extension (one step x2 or /2), then freeze to results/summary/lr_pick.json (never recomputed).
  m1      0.6B and 1.7B x {lora, rslora, dora, qlora} x seeds 1-3 at the frozen rate (0.6B seed 1 reused).
  r1      LoRA r = 4 and 64 (alpha = 2r) x 0.6B and 1.7B x seeds 1-3.
  s1      4B x {lora, rslora, dora, qlora} x seeds 1-3.
Every trained run except the learning-rate candidates that were not chosen is then evaluated.
Finished work is skipped (train_sft.py and run_eval.py both check the record), so the queue can be
re-run after a crash. --shard i/n runs every n-th job, for several instances working on one phase.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, ROOT  # noqa: E402
from train_sft import lr_tag  # noqa: E402

import yaml  # noqa: E402

METHODS = ['lora', 'rslora', 'dora', 'qlora']
SEEDS = [1, 2, 3]
PY = [sys.executable, '-I']
PICK = RESULTS / 'summary' / 'lr_pick.json'


def run_id(model, method, rank, lr, seed):
    return f'p1-{model}-{method}-r{rank}-lr{lr_tag(lr)}-s{seed}'


def record(rid):
    path = RESULTS / rid / 'run_record.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def sh(cmd, log):
    log.write(f"\n[{time.strftime('%F %T')}] $ {' '.join(map(str, cmd))}\n")
    log.flush()
    code = subprocess.call([str(c) for c in cmd], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    log.write(f"[{time.strftime('%F %T')}] exit {code}\n")
    log.flush()
    return code


def train(model, method, lr, seed, log, rank=16):
    cmd = PY + ['scripts/train_sft.py', '--config', f'configs/p1_{method}.yaml', '--model', model,
                '--lr', lr, '--seed', seed, '--rank', rank]
    if rank != 16:
        cmd += ['--alpha', 2 * rank]
    return sh(cmd, log)


def evaluate(rid, log):
    rec = record(rid)
    if rec is None:
        return 1
    if rec.get('status') == 'evaluated':
        return 0
    return sh(PY + ['scripts/eval/run_eval.py', '--run', rid], log)


def val_loss(rid):
    rec = record(rid)
    loss = (rec or {}).get('validation', {}).get('loss')
    return loss if loss is not None and math.isfinite(loss) else None


def grid():
    return [float(x) for x in yaml.safe_load((ROOT / 'configs' / 'lr_grid.yaml').read_text())['grid']]


def lrpick(log, shard):
    if PICK.exists():
        print(f'learning rates already frozen: {PICK}')
        return json.loads(PICK.read_text())
    values = grid()
    jobs = [(m, lr) for m in METHODS for lr in values]
    for m, lr in shard(jobs):
        train('0.6b', m, lr, 1, log)
    if shard.n > 1:
        return None  # the freeze happens in a single-shard pass once every shard is done
    out = {'rule': 'min validation loss, 0.6B, seed 1; one extension step if the best is at a grid end',
           'grid': values, 'methods': {}}
    for m in METHODS:
        tried = sorted(values)
        losses = {lr: val_loss(run_id('0.6b', m, 16, lr, 1)) for lr in tried}
        if any(v is None for v in losses.values()):
            raise RuntimeError(f'{m}: missing validation loss in {losses}')
        best = min(tried, key=lambda lr: losses[lr])
        extension = None
        if best in (tried[0], tried[-1]):
            extension = best / 2 if best == tried[0] else best * 2
            train('0.6b', m, extension, 1, log)
            losses[extension] = val_loss(run_id('0.6b', m, 16, extension, 1))
            if losses[extension] is None:
                raise RuntimeError(f'{m}: extension run {extension} has no validation loss')
            best = min(losses, key=lambda lr: losses[lr])
        out['methods'][m] = {'lr': best, 'extension': extension,
                             'val_loss': {lr_tag(lr): losses[lr] for lr in sorted(losses)},
                             'best_at_end_after_extension': best == extension}
    out['frozen_at'] = time.strftime('%F %T')
    PICK.parent.mkdir(parents=True, exist_ok=True)
    PICK.write_text(json.dumps(out, indent=1), encoding='utf-8')
    for m in METHODS:  # the chosen seed-1 runs are the main-grid seed-1 runs
        evaluate(run_id('0.6b', m, 16, out['methods'][m]['lr'], 1), log)
    return out


def chosen(method):
    if not PICK.exists():
        raise SystemExit('run the lrpick phase first')
    return json.loads(PICK.read_text())['methods'][method]['lr']


def grid_jobs(phase):
    if phase == 'm1':
        return [(s, m, 16, sd) for s in ('0.6b', '1.7b') for m in METHODS for sd in SEEDS]
    if phase == 'r1':
        return [(s, 'lora', r, sd) for s in ('0.6b', '1.7b') for r in (4, 64) for sd in SEEDS]
    if phase == 's1':
        return [('4b', m, 16, sd) for m in METHODS for sd in SEEDS]
    raise ValueError(phase)


class Shard:
    def __init__(self, spec):
        self.i, self.n = (int(x) for x in spec.split('/'))
        if not 0 <= self.i < self.n:
            raise SystemExit('--shard is i/n with 0 <= i < n')

    def __call__(self, jobs):
        return jobs[self.i::self.n]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('phase', choices=['lrpick', 'm1', 'r1', 's1'])
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--dry-run', action='store_true', help='print the job list and exit')
    args = parser.parse_args()
    shard = Shard(args.shard)
    if args.dry_run:
        jobs = ([('0.6b', m, 16, 1, lr) for m in METHODS for lr in grid()] if args.phase == 'lrpick' else
                [(s, m, r, sd, chosen(m)) for s, m, r, sd in grid_jobs(args.phase)])
        for s, m, r, sd, lr in shard(jobs):
            rid = run_id(s, m, r, lr, sd)
            rec = record(rid)
            print(rid, (rec or {}).get('status', 'todo'))
        return
    log_path = ROOT / 'logs' / f'queue_{args.phase}_{shard.i}of{shard.n}.log'
    log_path.parent.mkdir(exist_ok=True)
    failed = []
    with log_path.open('a', encoding='utf-8') as log:
        if args.phase == 'lrpick':
            lrpick(log, shard)
        else:
            for s, m, r, sd in shard(grid_jobs(args.phase)):
                lr = chosen(m)
                rid = run_id(s, m, r, lr, sd)
                if train(s, m, lr, sd, log, rank=r) != 0 or evaluate(rid, log) != 0:
                    failed.append(rid)
        log.write(f'\nQUEUE_DONE {args.phase} {args.shard} failed={failed}\n')
    print(f'done; failed={failed}; log {log_path}')


if __name__ == '__main__':
    main()

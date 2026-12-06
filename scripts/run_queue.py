#!/usr/bin/env python3
"""Run queue for the Paper 1 grid (vault: 4 Experiments/P1-M1, P1-R1, P1-S1).

Phases, in order:
  lrpick  0.6B, seed 1, every method x configs/lr_grid.yaml; choose by validation loss, end-of-grid
          extension (one step x2 or /2), then freeze to results/summary/lr_pick.json (never recomputed).
  m1      0.6B and 1.7B x {lora, rslora, dora, qlora} x seeds 1-3 at the frozen rate (0.6B seed 1 reused).
  r1      LoRA r = 4 and 64 (alpha = 2r) x 0.6B and 1.7B x seeds 1-3.
  s1      4B x {lora, rslora, dora, qlora} x seeds 1-3.
  p2      Paper 2 grid (vault: 4 Experiments/P2-M1): LoRA r16 at 2e-3, cells t_r, n, n_r (data/p2/<cell>/)
          x 0.6B and 1.7B x seeds 1-3, configs/p2_lora.yaml; evaluated on the Paper 1 tasks plus native.
  p2ctl     exploratory step-matched control T_S (data/p2/t_s, Decision Log 2026-12-05), as p2.
  p1en      Paper 1 exploratory control E (English originals of the training rows; Decision Log 2026-12-06):
          LoRA r16 at 2e-3 and 5e-4, 0.6B and 1.7B, seeds 1-3, configs/p1_lora.yaml, the Paper 1 tasks.
  p2ctl2    exploratory attribution controls (Decision Log 2026-12-05 "Attribution controls"), as p2:
          n_nx (N without translation rows), t_x (T plus N's translation rows), t_b (all of T at
          effective batch 110, configs/p2_lora_b110.yaml, so N's step count with T's tokens).
  p2native  the native prompt set for the reused runs: cell T (p1 LoRA r16 2e-3), the 5e-4 comparator and
          the untuned bf16 bases, at 0.6B and 1.7B.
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


def evaluate(rid, log, tasks=None):
    rec = record(rid)
    if rec is None:
        return 1
    if tasks is None and rec.get('status') == 'evaluated':
        return 0
    if tasks and all(t in (rec.get('metrics') or {}) for t in tasks):
        return 0
    return sh(PY + ['scripts/eval/run_eval.py', '--run', rid] + (['--tasks', ','.join(tasks)] if tasks else []), log)


P2_CELLS = ['t_r', 'n', 'n_r']
P2_LR = 2e-3
P2_TASKS = ['kazmmlu', 'belebele', 'flores_en_kk', 'flores_kk_en', 'heldout', 'lcb', 'native']


def p2_run_id(model, cell, seed, lr=P2_LR):
    return f'p2-{model}-{cell}-lora-r16-lr{lr_tag(lr)}-s{seed}'


def p2_jobs():
    return [(s, c, sd) for s in ('0.6b', '1.7b') for c in P2_CELLS for sd in SEEDS]


P2_CONTROL_CELLS = ['t_s']  # exploratory step-matched control (Decision Log 2026-12-05)


def p2ctl_jobs():
    return [(s, c, sd) for s in ('0.6b', '1.7b') for c in P2_CONTROL_CELLS for sd in SEEDS]


# exploratory attribution controls (Decision Log 2026-12-05 "Attribution controls"): cell -> config
P2_CONTROL2_CELLS = {'n_nx': 'configs/p2_lora.yaml', 't_x': 'configs/p2_lora.yaml', 't_b': 'configs/p2_lora_b110.yaml'}


def p2ctl2_jobs():
    return [(s, c, sd) for s in ('0.6b', '1.7b') for c in P2_CONTROL2_CELLS for sd in SEEDS]


def p2_phase_jobs(phase):
    return {'p2': p2_jobs, 'p2ctl': p2ctl_jobs, 'p2ctl2': p2ctl2_jobs}[phase]()


def p2_config(cell):
    return P2_CONTROL2_CELLS.get(cell, 'configs/p2_lora.yaml')


# Paper 1 exploratory control E: English originals of the training examples (Decision Log 2026-12-06
# "English-Alpaca control"). The Paper 1 LoRA recipe (configs/p1_lora.yaml) at the selected rate and at the
# exploratory lower rate; run ids take the `p2-<size>-en-...` form because train_sft names every --data run so.
P1EN_LRS = (2e-3, 5e-4)


def p1en_jobs():
    return [(s, lr, sd) for s in ('0.6b', '1.7b') for lr in P1EN_LRS for sd in SEEDS]


def p2_native_jobs():
    runs = [run_id(s, 'lora', 16, lr, sd) for s in ('0.6b', '1.7b') for lr in (2e-3, 5e-4) for sd in SEEDS]
    return [('run', r) for r in runs] + [('base', s) for s in ('0.6b', '1.7b')]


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
    parser.add_argument('phase', choices=['lrpick', 'm1', 'r1', 's1', 'p2', 'p2native', 'p2ctl', 'p2ctl2', 'p1en'])
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--dry-run', action='store_true', help='print the job list and exit')
    args = parser.parse_args()
    shard = Shard(args.shard)
    if args.dry_run and args.phase in ('p2', 'p2ctl', 'p2ctl2'):
        for s, c, sd in shard(p2_phase_jobs(args.phase)):
            print(p2_run_id(s, c, sd), (record(p2_run_id(s, c, sd)) or {}).get('status', 'todo'))
        return
    if args.dry_run and args.phase == 'p1en':
        for s, lr, sd in shard(p1en_jobs()):
            print(p2_run_id(s, 'en', sd, lr), (record(p2_run_id(s, 'en', sd, lr)) or {}).get('status', 'todo'))
        return
    if args.dry_run and args.phase == 'p2native':
        for kind, x in shard(p2_native_jobs()):
            rid = x if kind == 'run' else f'p1-{x}-untuned'
            print(rid, 'native' in ((record(rid) or {}).get('metrics') or {}))
        return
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
        elif args.phase in ('p2', 'p2ctl', 'p2ctl2'):
            for s, c, sd in shard(p2_phase_jobs(args.phase)):
                rid = p2_run_id(s, c, sd)
                code = sh(PY + ['scripts/train_sft.py', '--config', p2_config(c), '--model', s,
                                '--lr', P2_LR, '--seed', sd, '--rank', 16, '--data', c], log)
                if code != 0 or evaluate(rid, log, P2_TASKS) != 0:
                    failed.append(rid)
        elif args.phase == 'p1en':
            for s, lr, sd in shard(p1en_jobs()):
                rid = p2_run_id(s, 'en', sd, lr)
                code = sh(PY + ['scripts/train_sft.py', '--config', 'configs/p1_lora.yaml', '--model', s,
                                '--lr', lr, '--seed', sd, '--rank', 16, '--data', 'en'], log)
                if code != 0 or evaluate(rid, log) != 0:
                    failed.append(rid)
        elif args.phase == 'p2native':
            for kind, x in shard(p2_native_jobs()):
                if kind == 'run':
                    code = evaluate(x, log, ['native'])
                else:
                    rid = f'p1-{x}-untuned'
                    done = 'native' in ((record(rid) or {}).get('metrics') or {})
                    code = 0 if done else sh(PY + ['scripts/eval/run_eval.py', '--base', x, '--tasks', 'native'], log)
                if code != 0:
                    failed.append(x)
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

#!/usr/bin/env python3
"""Summarize *actual* recorded run results; does not invent evaluation scores."""
import argparse
import json
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('results'))
    parser.add_argument('--metric', type=str, default='eval_loss')
    args = parser.parse_args()
    groups = {}
    for path in args.root.rglob('run_record.json'):
        rec = json.loads(path.read_text(encoding='utf-8'))
        metric = rec.get('metrics', {}).get(args.metric)
        if metric is None:
            continue
        key = (rec.get('model_id'), rec.get('method'), bool(rec.get('quantize_4bit')))
        groups.setdefault(key, []).append(float(metric))
    if not groups:
        print(f'No actual saved scores found for {args.metric!r} in {args.root}')
        return
    for key, vals in sorted(groups.items(), key=lambda it: str(it[0])):
        print(f'{key}: n={len(vals)} mean={statistics.mean(vals):.5g}' +
              (f' std={statistics.stdev(vals):.5g}' if len(vals) >= 2 else ' std=NA (need >=2 seeds)'))
    print('Validation loss alone is not a publishable Kazakh quality benchmark.')


if __name__ == '__main__':
    main()

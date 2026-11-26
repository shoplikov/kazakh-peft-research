#!/usr/bin/env python3
"""Resolve and pin the Hugging Face commit of each Paper 1 model into configs/models.yaml.

Run once before the first run; every experiment then loads these exact revisions.
Refuses to overwrite an existing pin unless --force is given.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS_FILE  # noqa: E402

MODELS = {'0.6b': 'Qwen/Qwen3-0.6B', '1.7b': 'Qwen/Qwen3-1.7B', '4b': 'Qwen/Qwen3-4B-Instruct-2507'}


def main() -> None:
    import yaml
    from huggingface_hub import HfApi
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if MODELS_FILE.exists() and not args.force:
        print(MODELS_FILE.read_text())
        return
    api = HfApi()
    pins = {key: {'model_id': mid, 'revision': api.model_info(mid).sha} for key, mid in MODELS.items()}
    pins['_pinned_on'] = date.today().isoformat()
    MODELS_FILE.write_text(yaml.safe_dump(pins, sort_keys=False), encoding='utf-8')
    print(MODELS_FILE.read_text())


if __name__ == '__main__':
    main()

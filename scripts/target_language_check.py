#!/usr/bin/env python3
"""Training rows whose instruction asks for output in another language, and the script of their targets.

Review 2026-12-05 (M8): machine-translating Alpaca also translates the targets of "translate into English"
instructions, so the training data may teach answering in Kazakh when another language is requested.
A row counts when its instruction asks for output in English (or Russian): "ағылшын тіліне" (dative, not the
ablative "тілінен"), "ағылшынша", "into/to English". Its target is "latin" when it has more Latin than Cyrillic
letters; GlotLID labels the first 500 characters. Prints counts only (no text). Usage: python -I scripts/target_language_check.py [TRAIN.jsonl ...]
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# "into English": the dative "ағылшын тіліне" (not the ablative "тілінен", "from English"), "ағылшынша" or English.
INTO = {
    'English': re.compile(r'ағылшын\s+тіліне(?!н)|ағылшынша|into English|to English', re.I),
    'Russian': re.compile(r'орыс\s+тіліне(?!н)|into Russian', re.I),
}


def script(text: str) -> str:
    lat, cyr = len(re.findall(r'[A-Za-z]', text)), len(re.findall(r'[\u0400-\u04FF]', text))
    return 'latin' if lat > cyr else 'cyrillic' if cyr else 'other'


def check(rows: list[dict], lid=None) -> dict:
    out = {'rows': len(rows)}
    for lang, pat in INTO.items():
        hits = [r for r in rows if pat.search(r.get('instruction') or '')]
        out[f'into_{lang}'] = len(hits)
        out[f'into_{lang}_target_script'] = dict(Counter(script(r.get('output') or '') for r in hits))
        if lid:
            out[f'into_{lang}_target_glotlid'] = dict(Counter(
                lid((r.get('output') or '')[:500].replace('\n', ' ')) for r in hits))
    return out


def main() -> None:
    sys.path.insert(0, str(ROOT / 'scripts'))
    sys.path.insert(0, str(ROOT / 'scripts' / 'eval'))
    import metrics as M  # GlotLID, as in the evaluation harness
    paths = [Path(p) for p in sys.argv[1:]] or [ROOT / 'data' / 'processed' / 'train.jsonl']
    for p in paths:
        rows = [json.loads(line) for line in p.open(encoding='utf-8') if line.strip()]
        name = p.resolve().relative_to(ROOT) if p.resolve().is_relative_to(ROOT) else p
        print(name, json.dumps(check(rows, M.glotlid_label), ensure_ascii=False))


if __name__ == '__main__':
    main()

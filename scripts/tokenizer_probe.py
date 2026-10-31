#!/usr/bin/env python3
"""Qualitative tokenizer fragmenting probe; NOT a controlled linguistic study."""
import argparse
import json
import unicodedata

SENTENCES = [
    ('kk', 'Мен бүгін университет кітапханасына барып, қазақ тіліндегі мақаланы оқыдым.'),
    ('kk', 'Балалардың кітаптарымыздан алған әсерлері әртүрлі болды.'),
    ('kk', 'Қазақстанның ғылыми зерттеулеріндегі жаңа бағыттарды талқылайық.'),
    ('ru', 'Сегодня мы обсуждали новые направления научных исследований.'),
    ('en', 'Today we discussed new directions in scientific research.'),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    rows = []
    for model_id in args.models:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        for language, sentence in SENTENCES:
            text = unicodedata.normalize('NFC', sentence)
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            chars = sum(not c.isspace() for c in text)
            words = len(text.split())
            rows.append({'model': model_id, 'language': language,
                         'text': text, 'tokens': len(token_ids),
                         'characters_no_spaces': chars,
                         'tokens_per_word': round(len(token_ids) / max(words, 1), 3),
                         'characters_per_token': round(chars / max(len(token_ids), 1), 3)})
    content = json.dumps({'warning': 'Qualitative probe only; scale up with matched corpus and bootstrap CIs.',
                          'results': rows}, ensure_ascii=False, indent=2)
    print(content)
    if args.out:
        from pathlib import Path
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')


if __name__ == '__main__':
    main()

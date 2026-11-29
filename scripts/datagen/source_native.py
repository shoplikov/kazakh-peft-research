#!/usr/bin/env python3
"""Paper 2: native Kazakh passages for teacher generation and for the native prompt set.

Sources (Decision Log 2026-11-29 "Paper 2 native sources"):
  wiki           Kazakh Wikipedia, wikimedia/wikipedia 20231101.kk (training passages)
  fineweb-train  FineWeb-2 kaz_Cyrl train split (training passages)
  fineweb-test   FineWeb-2 kaz_Cyrl test split (native prompt set only; never trained on)
  crawl:DIR      kk pages of a crawl_domain.py crawl, e.g. crawl:data/raw/crawl/primeminister

Hub sources: parquet files are taken in a seeded order and their rows read in file order until --max-docs
documents are collected. Documents shorter than MIN_DOC_CHARS are skipped (short_doc). The rest are shuffled (seeded); heading and
list lines are dropped, and the text is cut into passages on paragraph boundaries (MIN_CHARS..MAX_CHARS,
at most PER_DOC per document). A passage is kept only if, in order (first failure is the reason):
  length      outside MIN_CHARS..MAX_CHARS after merging paragraphs
  letters     fewer than MIN_LETTER_SHARE of its characters are letters (tables, lists of numbers)
  boilerplate a line repeats or most lines are very short (menus, link lists)
  langid      GlotLID label is not kaz_Cyrl
  analyzer    share of Cyrillic words accepted by Apertium-kaz below MIN_ACCEPT (same gate as filter.py)
  exact_dup   identical after normalization to a passage already kept
  contaminated shares a word 13-gram with an evaluation set (overlap_check.eval_sets)
Writes data/raw/native/<name>.jsonl ({"id", "text", "source", "doc_id", "url"}) and <name>.manifest.json
(counts per reason, revisions, sha256; never text). Passages stay under data/raw (git-ignored, not released).
Usage: python -I scripts/datagen/source_native.py NAME --source wiki --n 30000 [--max-docs 200000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from common import DATA, normalize_text, sha256_file, write_json, write_jsonl  # noqa: E402

SOURCES = {  # name: (repo, revision, file prefix)
    'wiki': ('wikimedia/wikipedia', 'b04c8d1ceb', '20231101.kk/'),
    'fineweb-train': ('HuggingFaceFW/fineweb-2', 'af9c13333e', 'data/kaz_Cyrl/train/'),
    'fineweb-test': ('HuggingFaceFW/fineweb-2', 'af9c13333e', 'data/kaz_Cyrl/test/'),
}
SEED = 20261129
MIN_CHARS, MAX_CHARS, PER_DOC = 400, 2500, 2
MIN_DOC_CHARS = 1500  # skips most bot-made stubs (communes, rivers) and short web pages
HEADING_CHARS = 60  # a line shorter than this with no closing punctuation is a heading or list item
MIN_LETTER_SHARE = 0.70
MIN_ACCEPT = 0.80
OUT_DIR = DATA / 'raw' / 'native'


def is_heading(line: str) -> bool:
    return len(line) < HEADING_CHARS and not re.search(r'[.!?:;»")]$', line)


def chunks(text: str, lo: int = MIN_CHARS, hi: int = MAX_CHARS) -> list[str]:
    """Drop heading/list lines, then merge paragraphs greedily into passages of lo..hi characters;
    a paragraph longer than hi is skipped."""
    paras = [p.strip() for p in re.split(r'\n\s*\n|\n', text) if p.strip() and not is_heading(p.strip())]
    out, cur = [], ''
    for p in paras:
        if len(p) > hi:
            if len(cur) >= lo:
                out.append(cur)
            cur = ''
            continue
        if len(cur) + len(p) + 1 > hi:
            if len(cur) >= lo:
                out.append(cur)
            cur = p
        else:
            cur = f'{cur}\n{p}' if cur else p
    if len(cur) >= lo:
        out.append(cur)
    return out


def shape_reason(text: str) -> str | None:
    if not MIN_CHARS <= len(text) <= MAX_CHARS:
        return 'length'
    if sum(ch.isalpha() for ch in text) < MIN_LETTER_SHARE * len(text):
        return 'letters'
    lines = [ln.strip() for ln in text.split('\n') if ln.strip()]
    if len(lines) != len(set(lines)) or (len(lines) >= 4 and sum(len(ln) < 40 for ln in lines) > len(lines) / 2):
        return 'boilerplate'
    return None


def select(docs, n: int, langid, accept_share, eval_grams: set | None, per_doc: int = PER_DOC,
           min_doc_chars: int = MIN_DOC_CHARS):
    """docs: iterable of (doc_id, url, text, source). Returns kept passages and reason counts."""
    from overlap_check import ngrams
    kept, seen, reasons = [], set(), Counter()
    for doc_id, url, text, source in docs:
        if len(text or '') < min_doc_chars:
            reasons['short_doc'] += 1
            continue
        taken = 0
        for i, p in enumerate(chunks(text)):
            if taken >= per_doc or len(kept) >= n:
                break
            r = shape_reason(p)
            if r is None and langid(p) != 'kaz_Cyrl':
                r = 'langid'
            if r is None:
                share = accept_share(p)
                if share is None or share < MIN_ACCEPT:
                    r = 'analyzer'
            h = hashlib.sha1(normalize_text(p).encode()).hexdigest()
            if r is None and h in seen:
                r = 'exact_dup'
            if r is None and eval_grams and ngrams(p) & eval_grams:
                r = 'contaminated'
            if r:
                reasons[r] += 1
                continue
            seen.add(h)
            kept.append({'id': f'{source}-{doc_id}-{i}', 'text': p, 'source': source, 'doc_id': str(doc_id),
                         'url': url})
            taken += 1
        if len(kept) >= n:
            break
    reasons['kept'] = len(kept)
    return kept, reasons


def hf_docs(source: str, max_docs: int, seed: int = SEED):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    repo, rev, prefix = SOURCES[source]
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type='dataset', revision=rev)
                   if f.startswith(prefix) and f.endswith('.parquet'))
    rng = random.Random(seed)
    rng.shuffle(files)
    docs, used = [], []
    for f in files:  # files in seeded order; rows streamed in batches (a FineWeb-2 file does not fit in 16 GB RAM)
        path = hf_hub_download(repo, f, repo_type='dataset', revision=rev)
        used.append(f)
        pf = pq.ParquetFile(path)
        cols = [c for c in ('id', 'url', 'text') if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=2000, columns=cols):
            d = batch.to_pydict()
            docs.extend(zip(d['id'], d.get('url', [''] * len(d['id'])), d['text']))
            if len(docs) >= max_docs:
                break
        if len(docs) >= max_docs:
            break
    rng.shuffle(docs)
    docs = docs[:max_docs]
    meta = {'repo': repo, 'revision': rev, 'files': used, 'docs_read': len(docs)}
    return [(d, u, t, source) for d, u, t in docs], meta


def page_date(crawl_dir: Path, sha1: str) -> str | None:
    """Publication date (YYYY-MM-DD) from the stored HTML, via trafilatura metadata; None if absent."""
    import gzip
    from trafilatura import extract_metadata
    path = crawl_dir / 'html' / f'{sha1}.html.gz'
    if not path.exists():
        return None
    m = extract_metadata(gzip.open(path, 'rt', encoding='utf-8').read())
    return m.date if m and m.date else None


def crawl_docs(crawl_dir: Path, seed: int = SEED, min_date: str | None = None):
    rows = [json.loads(line) for line in open(crawl_dir / 'pages.jsonl', encoding='utf-8')]
    pages = {}
    for r in rows:  # last fetch of each URL wins; kk pages with text only
        if r.get('status') == 200 and r.get('lang') == 'kk' and r.get('text'):
            pages[r['url']] = r
    dates = Counter()
    if min_date:  # keep pages dated on or after min_date (YYYY-MM or YYYY-MM-DD); undated pages are dropped
        kept = {}
        for u, r in pages.items():
            d = page_date(crawl_dir, r.get('sha1', ''))
            dates['undated' if d is None else ('kept' if d >= min_date else 'too_old')] += 1
            if d is not None and d >= min_date:
                kept[u] = r
        pages = kept
    docs = sorted(pages.values(), key=lambda r: r['url'])
    random.Random(seed).shuffle(docs)
    name = f'crawl-{crawl_dir.name}'
    meta = {'crawl_dir': str(crawl_dir), 'pages_jsonl_sha256': sha256_file(crawl_dir / 'pages.jsonl'),
            'docs_read': len(docs), 'min_date': min_date, 'date_filter': dict(dates)}
    return [(hashlib.sha1(r['url'].encode()).hexdigest()[:12], r['url'], r['text'], name) for r in docs], meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--source', required=True, help='wiki | fineweb-train | fineweb-test | crawl:DIR')
    ap.add_argument('--n', type=int, required=True, help='passages to keep')
    ap.add_argument('--max-docs', type=int, default=200_000)
    ap.add_argument('--per-doc', type=int, default=PER_DOC)
    ap.add_argument('--min-doc-chars', type=int, default=MIN_DOC_CHARS)
    ap.add_argument('--no-contamination', action='store_true')
    ap.add_argument('--min-date', help='crawl sources only: keep pages dated on/after this (YYYY-MM[-DD])')
    a = ap.parse_args()

    from metrics import apertium_counts, glotlid_label
    if a.source.startswith('crawl:'):
        docs, meta = crawl_docs(Path(a.source.split(':', 1)[1]), min_date=a.min_date)
    else:
        docs, meta = hf_docs(a.source, a.max_docs)

    def accept_share(text):
        ok, total = apertium_counts(text)
        return ok / total if total else None

    grams = None
    if not a.no_contamination:
        from overlap_check import eval_sets, ngrams
        grams = set()
        for items in eval_sets().values():
            for _, t in items:
                grams |= ngrams(t)
    kept, reasons = select(docs, a.n, glotlid_label, accept_share, grams, a.per_doc, a.min_doc_chars)
    out = OUT_DIR / f'{a.name}.jsonl'
    write_jsonl(out, kept)
    write_json(out.with_suffix('.manifest.json'), {
        'name': a.name, 'source': a.source, **meta, 'seed': SEED, 'n_target': a.n, 'per_doc': a.per_doc, 'min_doc_chars': a.min_doc_chars, 'heading_chars': HEADING_CHARS,
        'chars': [MIN_CHARS, MAX_CHARS], 'min_letter_share': MIN_LETTER_SHARE, 'min_accept': MIN_ACCEPT,
        'contamination_checked': grams is not None, 'reasons': dict(reasons),
        'docs_used': len({p['doc_id'] for p in kept}), 'output_sha256': sha256_file(out)})
    print(dict(reasons))


if __name__ == '__main__':
    main()

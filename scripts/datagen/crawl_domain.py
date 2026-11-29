#!/usr/bin/env python3
"""Paper 2: polite crawl of one site and kk/ru/en page alignment (targeted native layer).

Rules (Decision Log 2026-11-29, Paper 2 plan): robots.txt is obeyed, including Crawl-delay; at most one
request per --delay seconds (never below 1 s); only same-host links matching --allow are followed; every page
is recorded with its URL and fetch time. Raw HTML goes to data/raw/crawl/<site>/ (git-ignored, never released).
A site is crawled only after its terms are recorded in its dataset note.

  crawl  SITE --seed URL [--seed URL ...] [--sitemap URL] --allow REGEX [--max-pages N] [--delay S]
         writes data/raw/crawl/<site>/pages.jsonl (one line per fetched page; resumable) and html/<sha1>.html.gz
  align  SITE [--lang-pattern REGEX]
         groups pages into kk/ru/en sets by hreflang alternates, else by the URL with its language segment
         masked; writes data/raw/crawl/<site>/aligned.jsonl and align.json (counts only)
Text is extracted with trafilatura (installed on the AWS image; imported lazily).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.robotparser
from collections import Counter, deque
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, read_jsonl, write_json, write_jsonl  # noqa: E402

USER_AGENT = 'kazpeft-research-crawler/0.1 (academic, non-commercial; obeys robots.txt)'
MIN_DELAY = 1.0
LANGS = ('kk', 'ru', 'en')
LANG_ALIASES = {'kk': 'kk', 'kz': 'kk', 'kaz': 'kk', 'kk-kz': 'kk', 'ru': 'ru', 'rus': 'ru', 'ru-ru': 'ru',
                'en': 'en', 'eng': 'en', 'en-us': 'en', 'en-gb': 'en'}
DEFAULT_LANG_PATTERN = r'(?:(?<=/)|(?<=[?&]lang=))(kk|kz|ru|en)(?=/|$|&|\?)'  # /kz/... or ?lang=kk
SKIP_EXT = re.compile(r'\.(pdf|docx?|xlsx?|pptx?|zip|rar|jpe?g|png|gif|svg|mp4|mp3|webp|ico|css|js)$', re.I)


def norm_url(url: str) -> str:
    url, _ = urldefrag(url.strip())
    s = urlsplit(url)
    path = re.sub(r'/{2,}', '/', s.path) or '/'
    return urlunsplit((s.scheme.lower(), s.netloc.lower(), path, s.query, ''))


def canon_lang(code: str | None) -> str | None:
    return LANG_ALIASES.get((code or '').strip().lower()) if code else None


def _path_query(url: str) -> str:
    s = urlsplit(url)
    return s.path + ('?' + s.query if s.query else '')


def lang_of_url(url: str, pattern: str = DEFAULT_LANG_PATTERN) -> str | None:
    m = re.search(pattern, _path_query(url), re.I)
    return canon_lang(m.group(1)) if m else None


def align_key(url: str, pattern: str = DEFAULT_LANG_PATTERN) -> str:
    u = norm_url(url)
    return urlsplit(u).netloc + re.sub(pattern, '{lang}', _path_query(u), count=1, flags=re.I)


def siblings(url: str, pattern: str = DEFAULT_LANG_PATTERN) -> list[str]:
    """The same URL with its language code swapped for each other language (keeps the site's kk spelling)."""
    m = re.search(pattern, _path_query(url), re.I)
    if not m:
        return []
    own = canon_lang(m.group(1))
    kk_code = m.group(1) if own == 'kk' else 'kk'
    u = norm_url(url)
    s = urlsplit(u)
    out = []
    for lang in LANGS:
        if lang == own:
            continue
        code = kk_code if lang == 'kk' else lang
        pq = re.sub(pattern, code, _path_query(u), count=1, flags=re.I)
        path, _, query = pq.partition('?')
        out.append(urlunsplit((s.scheme, s.netloc, path, query, '')))
    return out


def add_prefix(url: str, prefix: str) -> str:
    """Insert a language path prefix (e.g. '/kz') into a sitemap URL that has none."""
    if not prefix:
        return url
    s = urlsplit(url)
    if s.path.startswith(prefix.rstrip('/') + '/'):
        return url
    return urlunsplit((s.scheme, s.netloc, prefix.rstrip('/') + s.path, s.query, ''))


def item_id(url: str | None, item_pattern: str | None) -> str | None:
    if not (url and item_pattern):
        return None
    m = re.search(item_pattern, _path_query(url))
    return ''.join(g or '' for g in m.groups()) if m else None  # all groups, e.g. section + number


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.alternates, self.html_lang = [], {}, None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'html' and a.get('lang'):
            self.html_lang = canon_lang(a['lang'].split('_')[0]) or canon_lang(a['lang'].split('-')[0])
        elif tag == 'a' and a.get('href'):
            self.links.append(a['href'])
        elif tag == 'link' and (a.get('rel') or '').lower() == 'alternate' and a.get('hreflang') and a.get('href'):
            lang = canon_lang(a['hreflang']) or canon_lang(a['hreflang'].split('-')[0])
            if lang:
                self.alternates[lang] = a['href']


def parse_links(html: str, base: str) -> tuple[list[str], dict[str, str], str | None]:
    p = _Links()
    try:
        p.feed(html)
    except Exception:  # malformed markup: keep what was parsed
        pass
    links = [norm_url(urljoin(base, h)) for h in p.links if not h.startswith(('mailto:', 'tel:', 'javascript:'))]
    alts = {k: norm_url(urljoin(base, v)) for k, v in p.alternates.items()}
    return links, alts, p.html_lang


def in_scope(url: str, host: str, allow: re.Pattern) -> bool:
    s = urlsplit(url)
    return s.scheme in ('http', 'https') and s.netloc == host and not SKIP_EXT.search(s.path) and bool(allow.search(url))


GLOT = {'kk': 'kaz_Cyrl', 'ru': 'rus_Cyrl', 'en': 'eng_Latn'}


def align(pages: list[dict], pattern: str = DEFAULT_LANG_PATTERN, langid=None,
          item_pattern: str | None = None) -> list[dict]:
    """Group pages that are language versions of one another; keep groups with kk and at least one of ru/en.

    With langid (text -> GlotLID label), a page whose text is not in its URL language is dropped first
    (gov.kz serves the Russian text under ?lang=en/kk when a version is missing).
    With item_pattern (regex with one group, e.g. r'-(\\d+)$'), a page counts only if the item ID of the URL
    requested equals that of the URL finally served (a missing translation that redirects to a homepage is
    dropped), and pages are grouped by host + item ID instead of by URL key.
    """
    by_url = {p['url']: p for p in pages if p.get('status') == 200 and p.get('text')
              and (langid is None or langid(p['text']) == GLOT.get(p.get('lang')))
              and (item_pattern is None or (item_id(p['url'], item_pattern) is not None and
                                            item_id(p['url'], item_pattern) == item_id(p.get('final_url', p['url']),
                                                                                       item_pattern)))}
    parent = {u: u for u in by_url}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union(a, b):
        if a in parent and b in parent:
            parent[find(a)] = find(b)

    keys = {}
    for u, p in by_url.items():
        for alt in (p.get('alternates') or {}).values():
            union(u, alt)
        k = (urlsplit(u).netloc + '#' + item_id(u, item_pattern)) if item_pattern else align_key(u, pattern)
        if item_pattern or '{lang}' in k:
            if k in keys:
                union(u, keys[k])
            else:
                keys[k] = u
    groups = {}
    for u, p in by_url.items():
        lang = p.get('lang')
        if lang in LANGS:
            groups.setdefault(find(u), {}).setdefault(lang, p)
    out = []
    for g in groups.values():
        if 'kk' in g and ('ru' in g or 'en' in g):
            out.append({'id': hashlib.sha1(g['kk']['url'].encode()).hexdigest()[:16],
                        **{lang: {'url': g[lang]['url'], 'title': g[lang].get('title', ''), 'text': g[lang]['text']}
                           for lang in LANGS if lang in g}})
    return out


def sitemap_locs(xml: str) -> list[str]:
    return [u.replace('&amp;', '&') for u in re.findall(r'<loc>\s*([^<\s]+)\s*</loc>', xml)]


def read_sitemaps(sess, url: str, shard_re: re.Pattern, rp, wait: float, limit: int = 2000) -> list[str]:
    """Expand a sitemap (or sitemap index, recursively) into page URLs; only shards matching shard_re are read."""
    pages, todo, seen = [], [url], set()
    while todo and len(seen) < limit:
        sm = todo.pop(0)
        if sm in seen or not rp.can_fetch(USER_AGENT, sm):
            continue
        seen.add(sm)
        time.sleep(wait)
        r = sess.get(sm, timeout=60)
        if r.status_code != 200:
            continue
        for loc in sitemap_locs(r.text):
            if re.search(r'\.xml(\.gz)?$', urlsplit(loc).path):
                if shard_re.search(loc):
                    todo.append(loc)
            else:
                pages.append(norm_url(loc))
    return pages


def crawl(site: str, seeds: list[str], allow: str, max_pages: int, delay: float, sitemap: str | None,
          pattern: str, shard: str = '.', follow_links: bool = False, follow_alternates: bool = False,
          with_siblings: bool = True, sitemap_prefix: str = '') -> None:
    import requests
    import trafilatura
    root = DATA / 'raw' / 'crawl' / site
    (root / 'html').mkdir(parents=True, exist_ok=True)
    log = root / 'pages.jsonl'
    done = {r['url'] for r in read_jsonl(log)} if log.exists() else set()
    host = urlsplit(norm_url(seeds[0])).netloc
    rp = urllib.robotparser.RobotFileParser(f'https://{host}/robots.txt')
    rp.read()
    wait = max(MIN_DELAY, delay, float(rp.crawl_delay(USER_AGENT) or 0))
    allow_re = re.compile(allow)
    sess = requests.Session()
    sess.headers['User-Agent'] = USER_AGENT
    queue = deque(norm_url(s) for s in seeds)
    if sitemap:
        queue.extend(add_prefix(u, sitemap_prefix) for u in read_sitemaps(sess, sitemap, re.compile(shard), rp, wait))
    seen, fetched, skipped = set(done), 0, Counter()
    with log.open('a', encoding='utf-8') as fh:
        while queue and fetched < max_pages:
            url = queue.popleft()
            if url in seen:
                continue
            seen.add(url)
            if not in_scope(url, host, allow_re):
                skipped['scope'] += 1
                continue
            if not rp.can_fetch(USER_AGENT, url):
                skipped['robots'] += 1
                continue
            time.sleep(wait)
            rec = {'url': url, 'fetched_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
            try:
                r = sess.get(url, timeout=30)
            except requests.RequestException as e:
                rec.update(status=None, error=type(e).__name__)
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
                continue
            rec['status'] = r.status_code
            fetched += 1
            if r.status_code == 200 and 'html' in r.headers.get('content-type', ''):
                html = r.text
                sha = hashlib.sha1(html.encode('utf-8')).hexdigest()
                with gzip.open(root / 'html' / f'{sha}.html.gz', 'wt', encoding='utf-8') as g:
                    g.write(html)
                links, alts, html_lang = parse_links(html, r.url)
                meta = trafilatura.extract_metadata(html)
                rec.update(final_url=norm_url(r.url), sha1=sha, alternates=alts,
                           lang=lang_of_url(url, pattern) or html_lang, html_lang=html_lang,
                           title=(meta.title if meta else '') or '',
                           text=trafilatura.extract(html, include_comments=False, include_tables=False) or '')
                nxt = (siblings(url, pattern) if with_siblings else []) + (list(alts.values()) if follow_alternates else [])
                queue.extendleft(u for u in nxt if u not in seen)  # finish a language group first
                if follow_links:
                    queue.extend(u for u in links if u not in seen)
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()
    write_json(root / 'crawl.json', {'site': site, 'host': host, 'allow': allow, 'delay_s': wait,
                                     'sitemap': sitemap, 'shard': shard, 'follow_links': follow_links,
                                     'follow_alternates': follow_alternates, 'siblings': with_siblings,
                                     'sitemap_prefix': sitemap_prefix,
                                     'user_agent': USER_AGENT, 'fetched_this_run': fetched, 'pages_total': len(seen),
                                     'skipped': dict(skipped), 'queue_left': len(queue),
                                     'finished_at': datetime.now(timezone.utc).isoformat(timespec='seconds')})
    print(site, 'fetched', fetched, 'skipped', dict(skipped), 'queue', len(queue))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('crawl')
    c.add_argument('site')
    c.add_argument('--seed', action='append', required=True)
    c.add_argument('--sitemap')
    c.add_argument('--allow', required=True, help='regex every followed URL must match')
    c.add_argument('--max-pages', type=int, default=2000)
    c.add_argument('--delay', type=float, default=MIN_DELAY)
    c.add_argument('--lang-pattern', default=DEFAULT_LANG_PATTERN)
    c.add_argument('--shard', default='.', help='regex a sitemap shard URL must match to be read')
    c.add_argument('--follow-links', action='store_true', help='also follow in-scope <a> links (default: '
                   'sitemap pages, seeds and language siblings only)')
    c.add_argument('--sitemap-prefix', default='', help="language path prefix for sitemap URLs without one, e.g. /kz")
    c.add_argument('--follow-alternates', action='store_true', help='also follow hreflang alternates')
    c.add_argument('--no-siblings', action='store_true', help='do not request language-swapped sibling URLs')
    al = sub.add_parser('align')
    al.add_argument('site')
    al.add_argument('--lang-pattern', default=DEFAULT_LANG_PATTERN)
    al.add_argument('--item-pattern', help=r"regex with one group for the item ID, e.g. '-(\d+)$'")
    al.add_argument('--no-langid', action='store_true', help='skip the GlotLID page check (smoke tests only)')
    a = ap.parse_args()
    if a.cmd == 'crawl':
        crawl(a.site, a.seed, a.allow, a.max_pages, a.delay, a.sitemap, a.lang_pattern, a.shard, a.follow_links,
              a.follow_alternates, not a.no_siblings, a.sitemap_prefix)
    else:
        root = DATA / 'raw' / 'crawl' / a.site
        pages = read_jsonl(root / 'pages.jsonl')
        langid = None
        if not a.no_langid:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
            from metrics import glotlid_label as langid
        groups = align(pages, a.lang_pattern, langid, a.item_pattern)
        write_jsonl(root / 'aligned.jsonl', groups)
        write_json(root / 'align.json', {'site': a.site, 'pages': len(pages), 'groups': len(groups),
                                         'with_ru': sum('ru' in g for g in groups),
                                         'with_en': sum('en' in g for g in groups),
                                         'pages_by_lang': dict(Counter(p.get('lang') for p in pages)),
                                         'langid_checked': langid is not None})
        print(a.site, len(groups), 'aligned groups')


if __name__ == '__main__':
    main()

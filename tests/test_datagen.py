"""Paper 2 data tools: filter reasons and matched-budget mixing (no GPU, no model downloads)."""
import sys
from collections import Counter
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ('scripts', 'scripts/eval', 'scripts/datagen'):
    sys.path.insert(0, str(ROOT / p))

import filter as F  # noqa: E402
import mix  # noqa: E402

KK = 'Қазақстан Республикасы — Орталық Азиядағы мемлекет, астанасы Астана қаласы.'


def langid(text):
    if any(ch in 'әғқңөұүһі' for ch in text.lower()):
        return 'kaz_Cyrl'
    return 'rus_Cyrl' if any('а' <= ch <= 'я' for ch in text.lower()) else 'eng_Latn'


def row(i, out, lang='kk', instr=None):
    return {'id': str(i), 'instruction': instr or f'Сұрақ нөмірі {i} туралы айтып беріңіз', 'input': '',
            'output': out, 'lang': lang}


class FilterTest(unittest.TestCase):
    def test_reasons(self):
        ok = lambda t: 1.0
        self.assertIsNone(F.row_reason(row(1, KK), langid, ok))
        self.assertEqual(F.row_reason(row(2, ''), langid, ok), 'empty')
        self.assertEqual(F.row_reason(row(3, 'қысқа'), langid, ok), 'length')
        self.assertEqual(F.row_reason(row(4, 'This is an English answer of decent length.'), langid, ok), 'langid')
        self.assertEqual(F.row_reason(row(5, KK), langid, lambda t: 0.5), 'analyzer')
        self.assertEqual(F.row_reason(row(6, 'бір екі үш төрт ' * 6), langid, ok), 'loop')
        self.assertIsNone(F.row_reason(row(7, 'This is an English answer of decent length.', 'en'), langid, ok))

    def test_dedup_and_contamination(self):
        from overlap_check import ngrams
        rows = [row(1, KK), row(2, KK, instr='Сұрақ нөмірі 1 туралы айтып беріңіз'),
                row(3, 'Алматы қаласы еліміздің ең ірі мәдени және қаржы орталығы болып табылады деп айтуға толық негіз бар', instr='Басқа сұрақ мүлдем бөлек тақырыпта')]
        grams = ngrams(rows[2]['output'])
        kept, reasons = F.filter_rows(rows, langid, lambda t: 1.0, grams)
        self.assertEqual([r['id'] for r in kept], ['1'])
        self.assertEqual(reasons['exact_dup'], 1)
        self.assertEqual(reasons['contaminated'], 1)


class MixTest(unittest.TestCase):
    def test_budget_and_share(self):
        count = lambda r: r['n']
        kk = [{'id': f'k{i}', 'n': 10, 'lang': 'kk'} for i in range(1000)]
        rp = [{'id': f'r{i}', 'n': 10, 'lang': 'en'} for i in range(1000)]
        rows, st = mix.build(kk, rp, 0.2, count, budget=5000)
        self.assertEqual(st['tokens_total'], 5000)
        self.assertAlmostEqual(st['replay_share_actual'], 0.2)
        self.assertEqual(len({r['id'] for r in rows}), len(rows))
        rows2, _ = mix.build(kk, rp, 0.2, count, budget=5000)
        self.assertEqual([r['id'] for r in rows], [r['id'] for r in rows2])

    def test_parallel_cap_same_rows(self):
        count = lambda r: r['n']
        kk = [{'id': f'k{i}', 'n': 10} for i in range(1000)]
        rp = [{'id': f'r{i}', 'n': 10} for i in range(1000)]
        par = [{'id': f'p{i}', 'n': 10} for i in range(1000)]
        n, st = mix.build(kk, [], 0.0, count, budget=5000, parallel_pool=par, parallel_cap=0.2)
        nr, st2 = mix.build(kk, rp, 0.2, count, budget=5000, parallel_pool=par, parallel_cap=0.2)
        self.assertAlmostEqual(st['parallel_share_actual'], 0.2)
        self.assertEqual(st2['tokens_total'], 5000)
        pick = lambda rows, c: sorted(r['id'] for r in rows if r['id'][0] == c)
        self.assertEqual(pick(n, 'p'), pick(nr, 'p'))  # same parallel rows in N and N+R
        tr, _ = mix.build(kk, rp, 0.2, count, budget=5000)
        self.assertEqual(pick(tr, 'r'), pick(nr, 'r'))  # same replay rows in T+R and N+R

    def test_max_length_fit_and_truncated_count(self):
        count = lambda r: r['n']
        kk = [{'id': f'k{i}', 'n': 10 if i % 2 else 50} for i in range(2000)]  # half longer than max_length
        rp = [{'id': f'r{i}', 'n': 10 if i % 2 else 50} for i in range(1000)]
        par = [{'id': f'p{i}', 'n': 10 if i % 2 else 50} for i in range(1000)]
        rows, st = mix.build(kk, rp, 0.2, count, budget=5000, parallel_pool=par, parallel_cap=0.2, max_length=20)
        self.assertTrue(all(r['n'] <= 20 for r in rows))  # Paper 2 pools: rows that would be truncated are dropped
        self.assertEqual(st['tokens_total'], 5000)
        self.assertEqual(st['dropped_too_long'], {'kk': 1000, 'parallel': 500, 'replay': 500})
        # the Paper 1 translated pool is used as it is; a long row counts as max_length (train_sft truncates it)
        rows, st = mix.build(kk, rp, 0.2, count, budget=5000, max_length=20, kk_as_is=True)
        self.assertTrue(any(r['n'] == 50 for r in rows if r['id'][0] == 'k'))
        self.assertTrue(all(r['n'] <= 20 for r in rows if r['id'][0] == 'r'))
        self.assertEqual(st['tokens_total'], 5000)
        self.assertEqual(st['dropped_too_long']['kk'], 0)

    def test_small_pool_fails(self):
        with self.assertRaises(ValueError):
            mix.build([{'n': 10}] * 10, [], 0.0, lambda r: r['n'], budget=5000)


class GenerateTest(unittest.TestCase):
    def test_tasks_seeded_and_parse(self):
        import generate as G
        self.assertEqual(G.pick_tasks(50), G.pick_tasks(50))
        self.assertTrue(set(G.pick_tasks(200)) <= set(G.TASKS))
        txt = '<think>ойлау</think> Міне: {"instruction": "Астана қай жерде?", "output": "Есіл өзенінің бойында."}'
        self.assertEqual(G.parse(txt, False), {'instruction': 'Астана қай жерде?', 'output': 'Есіл өзенінің бойында.'})
        self.assertIsNone(G.parse('{"instruction": "Сұрақ"}', False))
        self.assertEqual(G.parse('{"instruction": "Сұрақ"}', True)['instruction'], 'Сұрақ')
        self.assertIsNone(G.parse('JSON жоқ', False))

    def test_row_hides_passage_for_standalone_tasks(self):
        import generate as G
        p = {'id': 'p1', 'text': KK, 'source': 'wiki'}
        g = {'instruction': 'Сұрақ', 'output': 'Жауап мәтіні'}
        self.assertEqual(G.to_row(p, 'qa', g, False)['input'], '')
        self.assertEqual(G.to_row(p, 'summary', g, False)['input'], KK)
        self.assertEqual(G.to_row(p, 'qa', g, True)['output'], '')
        msgs = G.build_messages(KK, 'qa', False)
        self.assertEqual([m['role'] for m in msgs], ['system', 'user'])


class CrawlTest(unittest.TestCase):
    def test_lang_and_key(self):
        import crawl_domain as C
        pm = 'https://primeminister.kz/kz/news/olzhas-bektenov-kezdesti-32160'
        gv = 'https://www.gov.kz/org/mti/press/article/details/817?lang=kk'
        self.assertEqual(C.lang_of_url(pm), 'kk')
        self.assertEqual(C.lang_of_url(gv), 'kk')
        self.assertEqual(C.lang_of_url(gv.replace('=kk', '=en')), 'en')
        self.assertIsNone(C.lang_of_url('https://primeminister.kz/about'))
        self.assertEqual(C.align_key(gv), C.align_key(gv.replace('=kk', '=ru')))
        self.assertEqual(C.norm_url('HTTPS://Primeminister.KZ//kz/news#top'), 'https://primeminister.kz/kz/news')

    def test_parse_links_and_scope(self):
        import re
        import crawl_domain as C
        html = ('<html lang="kk"><head><link rel="alternate" hreflang="ru" href="/ru/news/x-1">'
                '<link rel="alternate" hreflang="kk-KZ" href="/kz/news/y-1"></head>'
                '<body><a href="/kz/news/z-2#c">a</a><a href="mailto:a@b">m</a></body></html>')
        links, alts, lang = C.parse_links(html, 'https://primeminister.kz/kz/news/y-1')
        self.assertEqual(lang, 'kk')
        self.assertEqual(links, ['https://primeminister.kz/kz/news/z-2'])
        self.assertEqual(alts['ru'], 'https://primeminister.kz/ru/news/x-1')
        allow = re.compile(r'/(kz|ru|en)/news/')
        self.assertTrue(C.in_scope(links[0], 'primeminister.kz', allow))
        self.assertFalse(C.in_scope('https://primeminister.kz/kz/news/a.pdf', 'primeminister.kz', allow))
        self.assertFalse(C.in_scope('https://evil.kz/kz/news/a', 'primeminister.kz', allow))
        idx = '<sitemapindex><sitemap><loc> https://primeminister.kz/sitemap_news_kz_1.xml </loc></sitemap></sitemapindex>'
        self.assertEqual(C.sitemap_locs(idx), ['https://primeminister.kz/sitemap_news_kz_1.xml'])

    def test_align_by_hreflang_key_and_langid(self):
        import crawl_domain as C
        kk, ru, en = 'https://pm.kz/kz/news/a-1', 'https://pm.kz/ru/news/b-1', 'https://pm.kz/en/news/c-1'
        pages = [{'url': kk, 'status': 200, 'lang': 'kk', 'text': KK, 'alternates': {'ru': ru, 'en': en}},
                 {'url': ru, 'status': 200, 'lang': 'ru', 'text': 'Казахстан — государство.', 'alternates': {}},
                 {'url': en, 'status': 200, 'lang': 'en', 'text': 'Kazakhstan is a state.', 'alternates': {}},
                 {'url': 'https://gov.kz/d/9?lang=kk', 'status': 200, 'lang': 'kk', 'text': KK},
                 {'url': 'https://gov.kz/d/9?lang=en', 'status': 200, 'lang': 'en', 'text': 'Казахстан — государство.'},
                 {'url': 'https://gov.kz/d/7?lang=kk', 'status': 200, 'lang': 'kk', 'text': KK}]
        g = C.align(pages)
        self.assertEqual(len(g), 2)
        pm = next(x for x in g if x['kk']['url'] == kk)
        self.assertEqual((pm['ru']['url'], pm['en']['url']), (ru, en))
        g2 = C.align(pages, langid=langid)  # the gov.kz "en" page is Russian text: dropped, group gone
        self.assertEqual([x['kk']['url'] for x in g2], [kk])

    def test_siblings_and_item_guard(self):
        import crawl_domain as C
        self.assertEqual(C.siblings('https://primeminister.kz/kz/news/abc-32160'),
                         ['https://primeminister.kz/ru/news/abc-32160', 'https://primeminister.kz/en/news/abc-32160'])
        self.assertEqual(C.siblings('https://www.gov.kz/org/mti/press/article/details/817?lang=ru'),
                         ['https://www.gov.kz/org/mti/press/article/details/817?lang=kk',
                          'https://www.gov.kz/org/mti/press/article/details/817?lang=en'])
        self.assertEqual(C.siblings('https://primeminister.kz/en/news/abc-1')[0], 'https://primeminister.kz/kk/news/abc-1')
        ip = r'-(\d+)$'
        pages = [{'url': 'https://pm.kz/kz/news/a-5', 'final_url': 'https://pm.kz/news/kk-slug-5', 'status': 200,
                  'lang': 'kk', 'text': KK},
                 {'url': 'https://pm.kz/ru/news/a-5', 'final_url': 'https://pm.kz/news/ru-slug-5', 'status': 200,
                  'lang': 'ru', 'text': 'Казахстан — государство.'},
                 {'url': 'https://pm.kz/en/news/a-5', 'final_url': 'https://pm.kz/en', 'status': 200,
                  'lang': 'en', 'text': 'Homepage text in English.'}]
        g = C.align(pages, item_pattern=ip)
        self.assertEqual(len(g), 1)
        self.assertIn('ru', g[0])
        self.assertNotIn('en', g[0])  # redirected to the homepage: not a translation
        ip2 = r'/(decisions)/(\d{8}-\d+)$|/(news)/(?:[^/]*-)?(\d+)$'
        self.assertEqual(C.item_id('https://pm.kz/kz/decisions/14082019-595', ip2), 'decisions14082019-595')
        self.assertEqual(C.item_id('https://pm.kz/news/some-slug-32160', ip2), 'news32160')


class NativeTest(unittest.TestCase):
    def test_chunks_and_select(self):
        import source_native as S
        para = (KK + ' ') * 4  # ~300 chars
        doc = '\n\n'.join([para.strip()] * 1 + [para.strip() + ' Екі.', para.strip() + ' Үш.', 'x' * 3000])
        cs = S.chunks(doc)
        self.assertTrue(all(S.MIN_CHARS <= len(c) <= S.MAX_CHARS for c in cs))
        self.assertEqual(S.shape_reason('1 2 3 ' * 100), 'letters')
        self.assertEqual(S.shape_reason('\n'.join(['Басты бет.'] * 3 + [KK * 6])), 'boilerplate')
        docs = [('d1', '', doc, 'wiki'), ('d2', '', doc, 'wiki'), ('d3', '', 'This is English. ' * 40, 'wiki')]
        self.assertTrue(S.is_heading('Сыртқы сілтемелер'))
        self.assertFalse(S.is_heading('Астана — астана.'))
        self.assertEqual(S.select([('s', '', KK, 'wiki')], 5, langid, lambda t: 1.0, None)[1]['short_doc'], 1)
        kept, reasons = S.select(docs, 10, langid, lambda t: 1.0, None, min_doc_chars=0)
        self.assertEqual(len({p['text'] for p in kept}), len(kept))
        self.assertGreater(reasons['exact_dup'], 0)
        self.assertGreater(reasons['langid'], 0)
        self.assertTrue(all(p['source'] == 'wiki' for p in kept))
        k2, r2 = S.select(docs, 10, langid, lambda t: 0.5, None, min_doc_chars=0)
        self.assertEqual(k2, [])
        self.assertGreater(r2['analyzer'], 0)


class ReplayTest(unittest.TestCase):
    def test_oasst_first_turn_rank0_and_balance(self):
        import replay_pool as R
        base = {'deleted': False, 'review_result': True, 'synthetic': False}
        recs = [dict(base, message_id='p1', parent_id=None, role='prompter', lang='ru', text='Вопрос?', rank=None),
                dict(base, message_id='a1', parent_id='p1', role='assistant', lang='ru', text='Ответ 1', rank=0),
                dict(base, message_id='a2', parent_id='p1', role='assistant', lang='ru', text='Ответ 2', rank=1),
                dict(base, message_id='p2', parent_id=None, role='prompter', lang='de', text='Frage?', rank=None),
                dict(base, message_id='a3', parent_id='p2', role='assistant', lang='de', text='Antwort', rank=0),
                dict(base, message_id='p3', parent_id='a1', role='prompter', lang='ru', text='Ещё?', rank=None),
                dict(base, message_id='a4', parent_id='p3', role='assistant', lang='ru', text='Да', rank=0)]
        rows = R.oasst_rows(recs)
        self.assertEqual([(r['instruction'], r['output']) for r in rows], [('Вопрос?', 'Ответ 1')])
        aya = R.aya_rows([{'inputs': 'Q', 'targets': 'A', 'language_code': 'eng'},
                          {'inputs': 'Q', 'targets': 'A', 'language_code': 'kaz'}])
        self.assertEqual([r['lang'] for r in aya], ['en'])
        many = [{'id': f'e{i}', 'lang': 'en'} for i in range(5)] + [{'id': f'r{i}', 'lang': 'ru'} for i in range(2)]
        bal = R.balance(many, lambda r: 10, target=40)  # 2 ru + 2 en by alternation
        self.assertEqual(Counter(r['lang'] for r in bal), Counter({'en': 2, 'ru': 2}))
        bal2 = R.balance(many, lambda r: 10, target=60)  # ru runs out; en fills to the target
        self.assertEqual(Counter(r['lang'] for r in bal2), Counter({'en': 4, 'ru': 2}))
        self.assertEqual(bal, R.balance(many, lambda r: 10, target=40))


if __name__ == '__main__':
    unittest.main()


class ParallelTest(unittest.TestCase):
    def test_segments_and_rows(self):
        import parallel_rows as P
        kk = 'А' * 200 + '\n' + 'Б' * 410 + '\n' + 'В' * 50
        ru = 'а' * 190 + '\n' + 'б' * 400 + '\n' + 'в' * 200  # third pair: bad ratio
        r = Counter()
        segs = P.segments(kk, ru, 'ru', reasons=r)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0][0].count('\n'), 0)  # 'А' alone; 'Б'+'В' vs 'б' is a merge with a stray part
        self.assertEqual(r['merge_part'] + r['ratio'], 1)
        beads = P.align_paragraphs(['x' * 391, 'y' * 139], ['x' * 60, 'x' * 330, 'y' * 141], 1.0)
        self.assertEqual([(len(k), len(s)) for k, s in beads], [(1, 2), (1, 1)])  # a 1:2 split is found
        r2 = Counter()
        self.assertEqual(P.segments('Б' * 300 + ' 2019 5', 'б' * 300 + ' 2019 6', 'ru', reasons=r2), [])
        self.assertEqual(r2['numbers'], 1)
        g = {'id': 'x', 'kk': {'url': 'u', 'text': kk}, 'ru': {'url': 'v', 'text': ru}}
        rows, reasons = P.build([g])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['input'], segs[0][1])
        self.assertEqual(rows[0]['lang'], 'kk')
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'eval'))
        from gen import TRANSLATE
        evals = {t.split('\n')[0] for t in TRANSLATE.values()}
        for lang in P.TEMPLATES:
            self.assertFalse(set(P.TEMPLATES[lang]) & evals)


class SelectPromptsTest(unittest.TestCase):
    def test_reasons_and_rule(self):
        import select_prompts as S
        ok = lambda t: 1.0
        q = 'Қазақстанның астанасы қай қала және ол қашан көшірілді?'
        self.assertIsNone(S.prompt_reason(q, langid, ok))
        self.assertEqual(S.prompt_reason('', langid, ok), 'empty')
        self.assertEqual(S.prompt_reason('Неге?', langid, ok), 'length')
        self.assertEqual(S.prompt_reason('Мәтінде айтылған қала қалай аталады?', langid, ok), 'refers_text')
        self.assertEqual(S.prompt_reason('What is the capital of Kazakhstan today?', langid, ok), 'langid')
        self.assertEqual(S.prompt_reason(q, langid, lambda t: 0.5), 'analyzer')
        rows = [{'id': f'c{i}', 'instruction': f'{q} {i}-нұсқа', 'source': 'crawl-x', 'task': 'qa', 'passage_id': i}
                for i in range(5)]
        rows += [{'id': f'w{i}', 'instruction': f'{q} {i}-сұрақ', 'source': 'fineweb-test', 'task': 'qa',
                  'passage_id': 100 + i} for i in range(20)]
        rows.append(dict(rows[0], id='c99'))  # duplicate instruction
        chosen, reasons = S.select(rows, langid, ok, None, n=10)
        self.assertEqual(len(chosen), 10)
        self.assertEqual(reasons['chosen_crawl'], 5)
        self.assertEqual(reasons['crawl-x:exact_dup'], 1)
        again, _ = S.select(list(reversed(rows)), langid, ok, None, n=10)
        self.assertEqual([r['id'] for r in chosen], [r['id'] for r in again])

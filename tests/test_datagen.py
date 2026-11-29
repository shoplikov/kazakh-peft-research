"""Paper 2 data tools: filter reasons and matched-budget mixing (no GPU, no model downloads)."""
import sys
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

    def test_small_pool_fails(self):
        with self.assertRaises(ValueError):
            mix.build([{'n': 10}] * 10, [], 0.0, lambda r: r['n'], budget=5000)


if __name__ == '__main__':
    unittest.main()

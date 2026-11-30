import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in ('scripts', 'scripts/eval'):
    sys.path.insert(0, str(ROOT / p))

import p2_compare as P  # noqa: E402


class P2CompareTest(unittest.TestCase):
    def test_latin_major(self):
        self.assertEqual(P.latin_major('The cat sat.'), 1)
        self.assertEqual(P.latin_major('Мысық отырды.'), 0)
        self.assertEqual(P.latin_major('ok мысық'), 0)
        self.assertEqual(P.latin_major(''), 0)

    def test_bootstrap_difference_of_seed_means(self):
        a = [np.array([1, 1, 1, 0]), np.array([1, 1, 0, 0])]  # seed means 75, 50 -> 62.5
        b = [np.array([0, 0, 1, 0])]  # 25
        point, lo, hi = P.bootstrap({'a': a, 'b': b}, lambda x: 100 * x.mean(), lambda m: m['a'] - m['b'], 200)
        self.assertAlmostEqual(point, 37.5)
        self.assertLessEqual(lo, point)
        self.assertGreaterEqual(hi, point)

    def test_bootstrap_recovery(self):
        u, t, c = np.ones(10), np.zeros(10), np.array([1] * 5 + [0] * 5)
        point, _, _ = P.bootstrap({'c': [c], 't': [t], 'u': [u]}, lambda x: x.mean(),
                                  lambda m: (m['c'] - m['t']) / (m['u'] - m['t']), 100)
        self.assertAlmostEqual(point, 0.5)

    def test_bootstrap_rejects_unequal_items(self):
        with self.assertRaises(ValueError):
            P.bootstrap({'a': [np.zeros(3)], 'b': [np.zeros(4)]}, np.mean, lambda m: m['a'] - m['b'], 10)


if __name__ == '__main__':
    unittest.main()

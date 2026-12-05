import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import judge_breakdown as jb  # noqa: E402


class MaskedWinTest(unittest.TestCase):
    def test_full_mask_equals_mean(self):
        s = np.array([[1, 0.5, 0], [1, 1, 0.5]])
        r = jb.masked_win(s, np.ones_like(s), n=200)
        self.assertAlmostEqual(r['win'], s.mean())
        self.assertEqual(r['n'], 6)
        self.assertLessEqual(r['lo'], r['win'])
        self.assertGreaterEqual(r['hi'], r['win'])

    def test_decisive_mask_drops_ties(self):
        s = np.array([[1, 0.5, 0, 1]])
        r = jb.masked_win(s, (s != 0.5).astype(float), n=200)
        self.assertAlmostEqual(r['win'], 2 / 3)
        self.assertEqual(r['n'], 3)

    def test_empty_mask(self):
        r = jb.masked_win(np.ones((1, 3)), np.zeros((1, 3)))
        self.assertEqual(r['n'], 0)

    def test_source_of(self):
        self.assertEqual(jb.source_of('gen-fineweb-test-abc-0-qa'), 'fineweb')
        self.assertEqual(jb.source_of('gen-crawl-primeminister-heldout-x-0-qa'), 'gov')


if __name__ == '__main__':
    unittest.main()

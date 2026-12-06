"""Paper 1 exploratory control E (vault: Decision Log 2026-12-06 "English-Alpaca control")."""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts' / 'datagen'))
import alpaca_en as A  # noqa: E402
import run_queue  # noqa: E402
import train_sft  # noqa: E402


class Alignment(unittest.TestCase):
    def test_window_is_clipped(self):
        self.assertEqual(A.window(5, 100), range(0, 26))
        self.assertEqual(A.window(95, 100), range(0, 100))
        self.assertEqual(A.window(1000, 2000), range(740, 1021))

    def test_anchor_needs_global_agreement_and_similarity(self):
        self.assertTrue(A.is_anchor(7, 0.9, 7))
        self.assertFalse(A.is_anchor(7, 0.9, 8))
        self.assertFalse(A.is_anchor(7, 0.5, 7))

    def test_isolated_anchor_is_demoted(self):
        self.assertEqual(A.demote_isolated([0, None, -47, 0, 1, 1]), [0, None, None, 0, 1, 1])
        self.assertEqual(A.demote_isolated([3]), [3])

    def test_fill_between_agreeing_anchors(self):
        self.assertEqual(A.fill([0, None, None, 0], [9, 0, 5, 0]), [0, 0, 0, 0])

    def test_fill_at_an_offset_change_needs_the_window_best(self):
        # the rows between offsets 1 and -200: one matches the left offset, one the right, one neither
        self.assertEqual(A.fill([1, None, None, None, -200], [1, 1, -200, 33, -200]), [1, 1, -200, None, -200])

    def test_fill_before_the_first_and_after_the_last_anchor(self):
        self.assertEqual(A.fill([None, 0, None], [0, 0, 7]), [0, 0, None])

    def test_digit_agreement(self):
        pairs = [({'instruction': 'a 12 b 3', 'input': ''}, {'instruction': 'x 3 y 12', 'input': ''}),
                 ({'instruction': 'a 12', 'input': ''}, {'instruction': 'x 13', 'input': ''}),
                 ({'instruction': 'none', 'input': ''}, {'instruction': 'none', 'input': ''})]
        self.assertEqual(A.digit_agreement(pairs), {'pairs_with_digits': 2, 'agree': 1, 'share': 0.5})


class Queue(unittest.TestCase):
    def test_jobs(self):
        jobs = run_queue.p1en_jobs()
        self.assertEqual(len(jobs), 12)
        self.assertEqual({lr for _, lr, _ in jobs}, {2e-3, 5e-4})
        for i in range(3):  # three shards split by seed
            self.assertEqual({j[2] for j in jobs[i::3]}, {jobs[i][2]})

    def test_run_id_matches_the_trainer(self):
        cfg = {'model': '1.7b', 'data': 'en', 'method': 'lora', 'rank': 16, 'lr': 5e-4, 'seed': 2}
        self.assertEqual(run_queue.p2_run_id('1.7b', 'en', 2, 5e-4), train_sft.run_name(cfg))
        self.assertEqual(run_queue.p2_run_id('0.6b', 'n', 1), 'p2-0.6b-n-lora-r16-lr2e-3-s1')

    def test_same_step_count_as_the_translated_set(self):
        manifest = ROOT / 'data' / 'p2' / 'en' / 'manifest.json'
        if not manifest.exists():
            self.skipTest('data/p2/en not built here')
        import json
        rows = json.loads(manifest.read_text())['rows']
        self.assertEqual(math.ceil(rows / 32), math.ceil(20000 / 32))


if __name__ == '__main__':
    unittest.main()

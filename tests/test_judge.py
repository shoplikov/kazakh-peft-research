import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in ('scripts', 'scripts/eval'):
    sys.path.insert(0, str(ROOT / p))

import judge as J  # noqa: E402


class JudgeTest(unittest.TestCase):
    def test_parse_verdict(self):
        self.assertEqual(J.parse_verdict('Reason...\nVerdict: A'), 'first')
        self.assertEqual(J.parse_verdict('B is better.\n**Verdict:** B'), 'second')
        self.assertEqual(J.parse_verdict('Verdict: B\n...\nVerdict: tie'), 'tie')  # last line wins
        self.assertEqual(J.parse_verdict('<think>Verdict: A</think>Verdict: B'), 'second')
        self.assertIsNone(J.parse_verdict('I prefer the first answer.'))

    def test_score_maps_position_back_to_system(self):
        self.assertEqual(J.score_b('first', True), 1.0)
        self.assertEqual(J.score_b('first', False), 0.0)
        self.assertEqual(J.score_b('second', False), 1.0)
        self.assertEqual(J.score_b('tie', True), 0.5)
        self.assertEqual(J.score_b(None, False), 0.5)

    def test_order_is_deterministic_and_balanced(self):
        orders = [J.b_first(f'item{i}', 0) for i in range(2000)]
        self.assertEqual(orders, [J.b_first(f'item{i}', 0) for i in range(2000)])
        self.assertTrue(0.45 < sum(orders) / len(orders) < 0.55)
        self.assertNotEqual(orders[:50], [J.b_first(f'item{i}', 1) for i in range(50)])

    def test_win_rate_ci(self):
        w = np.array([[1.0] * 70 + [0.0] * 30, [1.0] * 60 + [0.5] * 40])
        r = J.win_rate(w, n=500)
        self.assertAlmostEqual(r['win_rate'], 0.75)
        self.assertLess(r['ci_low'], 0.75)
        self.assertGreater(r['ci_high'], 0.75)
        self.assertGreater(r['ci_low'], 0.5)
        self.assertEqual(r['run_pairs'], 2)

    def test_agreement(self):
        human = {'1': 'a', '2': 'b', '3': 'tie', '4': 'a'}
        judge = {'1': 'a', '2': 'tie', '3': 'tie', '4': 'b'}
        r = J.agreement(human, judge)
        self.assertEqual(r['human_non_tie'], 3)
        self.assertEqual(r['agree'], 1)
        self.assertFalse(r['passes'])

    def test_grade(self):
        self.assertEqual(J.parse_score('Good.\nScore: 4'), 4)
        self.assertEqual(J.parse_score('**Score:** 5'), 5)
        self.assertIsNone(J.parse_score('Score: 7'))
        m = J.grade_messages({'instruction': 'Сұрақ?', 'input': '', 'output': 'Жауап.'}, 'Мәтін.')
        self.assertIn('(none)', m[0]['content'])
        self.assertIn('Мәтін.', m[0]['content'])

    def test_prompt_shows_both_answers(self):
        m = J.messages('Сұрақ?', 'бірінші', '')
        self.assertIn('бірінші', m[0]['content'])
        self.assertIn('(empty)', m[0]['content'])


if __name__ == '__main__':
    unittest.main()

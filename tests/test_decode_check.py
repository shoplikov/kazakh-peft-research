"""decode_check.py: the '@card' predictions are read next to the greedy ones and compared item by item."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import decode_check as D  # noqa: E402


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


class StatsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / 'p1-0.6b-untuned'
        base = {'ref': 'the cat sat', 'new_tokens': 5, 'finished': True, 'glotlid': 'eng_Latn', 'apertium': [0, 0]}
        write(self.run / 'predictions' / 'flores_kk_en.jsonl',
              [dict(base, id='a', hyp='the cat sat'), dict(base, id='b', hyp='мысық отырды')])
        write(self.run / 'predictions' / 'flores_kk_en@card.jsonl',
              [dict(base, id='a', hyp='the cat sat'), dict(base, id='b', hyp='a cat was sitting')])

    def tearDown(self):
        self.tmp.cleanup()

    def test_suffix_selects_the_decoding(self):
        ids, arr, score = D.stats(self.run, 'latin_kken', 'greedy', 1.0)
        self.assertEqual(ids, ['flores_kk_en:a', 'flores_kk_en:b'])
        self.assertEqual(score(arr), 50.0)
        _, arr, score = D.stats(self.run, 'latin_kken', 'card', 1.0)
        self.assertEqual(score(arr), 100.0)

    def test_missing_file_gives_none(self):
        self.assertIsNone(D.stats(self.run, 'heldout_chrf', 'card', 1.0))

    def test_chrf_is_perfect_for_identical_text(self):
        _, arr, score = D.stats(self.run, 'flores_kk_en_chrfpp', 'card', 1.0)
        _, arr_g, score_g = D.stats(self.run, 'flores_kk_en_chrfpp', 'greedy', 1.0)
        self.assertGreater(score_g(arr_g[:1]), 99.9)
        self.assertLess(score_g(arr_g), score(arr) + 100)


if __name__ == '__main__':
    unittest.main()

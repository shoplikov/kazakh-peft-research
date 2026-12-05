import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'eval'))
import rating_html as rh  # noqa: E402

EX = [{'id': 'e1', 'task': 'qa', 'instruction': 'Сұрақ </script><b>', 'input': '', 'output': 'Жауап',
       'passage': 'Мәтін', 'passage_url': 'https://example.org'}]
PR = [{'id': 'p1', 'prompt': 'Сұрау', 'answer_a': 'A', 'answer_b': 'B'},
      {'id': 'p2', 'prompt': 'Сұрау 2', 'answer_a': 'A2', 'answer_b': 'B2'}]


def saved(html: str, marks: dict) -> str:
    """What the page's Save file button writes: the same page with the marks block filled."""
    return re.sub(r'(<script type="application/json" id="saved-marks">).*?(</script>)',
                  lambda m: m.group(1) + rh.embed(marks) + m.group(2), html, flags=re.S)


class RatingHtmlTest(unittest.TestCase):
    def test_build_embeds_items_safely(self):
        html = rh.build_html(EX, PR)
        self.assertNotIn('__EXAMPLES__', html)
        self.assertEqual(html.count('</script>'), 4)  # three data blocks and the code; the item text cannot close one
        self.assertEqual(rh.block(html, 'data-ex'), EX)
        self.assertEqual(rh.block(html, 'data-pr'), PR)
        self.assertEqual(rh.block(html, 'saved-marks'), {})

    def test_read_round_trip(self):
        marks = {'e1': {'value': '2', 'note': 'ok', 'kind': 'example'},
                 'p1': {'value': 'tie', 'kind': 'pair'}, 'p2': {'note': 'unsure'}}
        res = rh.parse_marks(saved(rh.build_html(EX, PR), marks), EX, PR)
        self.assertEqual(res['pairs'], [{'id': 'p1', 'label': 'tie'}])
        self.assertEqual(res['train'], [{'id': 'e1', 'score': 2}])
        self.assertEqual(res['unknown'], [])

    def test_refuses_other_items(self):
        html = rh.build_html(EX, PR)
        other = [dict(PR[0], answer_a='changed'), PR[1]]
        with self.assertRaises(SystemExit):
            rh.parse_marks(html, EX, other)


if __name__ == '__main__':
    unittest.main()

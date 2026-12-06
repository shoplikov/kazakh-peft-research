import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import compare_runs as C  # noqa: E402


def write(root: Path, run_id: str, **extra) -> None:
    d = root / run_id
    d.mkdir()
    (d / 'run_record.json').write_text(json.dumps({'run_id': run_id, 'metrics': {'x': 1}, **extra}))


class LoadRecordsTest(unittest.TestCase):
    def test_paper2_runs_are_not_pooled_into_paper1_cells(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            write(root, 'p1-0.6b-lora-r16-lr2e-3-s1')
            write(root, 'p1-0.6b-untuned')
            write(root, 'p2-0.6b-n-lora-r16-lr2e-3-s1', train_data='n')
            write(root, 'p1-0.6b-lora-r16-lr2e-3-s9', train_data='n')
            write(root, 'p1-0.6b-lora-r16-lr2e-3-s1-smoke', smoke=True)
            self.assertEqual(sorted(C.load_records(root)), ['p1-0.6b-lora-r16-lr2e-3-s1', 'p1-0.6b-untuned'])
            self.assertEqual(sorted(C.load_records(root, paper1_only=False)),
                             ['p1-0.6b-lora-r16-lr2e-3-s1', 'p1-0.6b-lora-r16-lr2e-3-s9', 'p1-0.6b-untuned',
                              'p2-0.6b-n-lora-r16-lr2e-3-s1'])


if __name__ == '__main__':
    unittest.main()

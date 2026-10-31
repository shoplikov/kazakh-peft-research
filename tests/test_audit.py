import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_jsonl import audit, normalize, load_records

class DataAuditTest(unittest.TestCase):
    def test_unicode_whitespace_normalization(self):
        self.assertEqual(normalize('  КІТАП  \n  '), 'кітап')

    def test_exact_overlap_detected(self):
        train = [{'instruction': 'Сәлем!', 'response': 'Сәлем!'}]
        val = [{'instruction': ' СӘЛЕМ! ', 'response': 'Сәлем!'}]
        self.assertEqual(audit(train, val)['shared_train_val_pairs'], 1)

    def test_example_files_disjoint(self):
        root = Path(__file__).resolve().parents[1]
        train = load_records(root / 'data/examples/train.jsonl')
        val = load_records(root / 'data/examples/val.jsonl')
        report = audit(train, val)
        self.assertEqual(report['shared_train_val_instructions'], 0)
        self.assertEqual(report['duplicate_pairs_in_train'], 0)

if __name__ == '__main__':
    unittest.main()

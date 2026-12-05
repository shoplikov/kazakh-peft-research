"""Exploratory attribution controls of Paper 2 (vault: Decision Log 2026-12-05 "Attribution controls")."""
import math
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_queue  # noqa: E402


class P2Ctl2(unittest.TestCase):
    def test_jobs_cover_cells_sizes_seeds(self):
        jobs = run_queue.p2ctl2_jobs()
        self.assertEqual(len(jobs), 18)
        self.assertEqual({c for _, c, _ in jobs}, {'n_nx', 't_x', 't_b'})

    def test_three_shards_split_by_seed(self):
        jobs = run_queue.p2ctl2_jobs()
        for i in range(3):
            self.assertEqual({sd for sd in [j[2] for j in jobs[i::3]]}, {jobs[i][2]})

    def test_configs(self):
        self.assertEqual(run_queue.p2_config('t_b'), 'configs/p2_lora_b110.yaml')
        self.assertEqual(run_queue.p2_config('n_nx'), 'configs/p2_lora.yaml')
        self.assertEqual(run_queue.p2_config('t_s'), 'configs/p2_lora.yaml')

    def test_t_b_matches_n_steps(self):
        base = yaml.safe_load((ROOT / 'configs' / 'p1_base.yaml').read_text())
        base.update(yaml.safe_load((ROOT / 'configs' / 'p2_lora_b110.yaml').read_text()))
        for size in ('0.6b', '1.7b'):
            self.assertEqual(base['effective_batch'] % base['micro_batch'][size], 0)
        self.assertEqual(math.ceil(20000 / base['effective_batch']), math.ceil(5807 / 32))
        p2 = yaml.safe_load((ROOT / 'configs' / 'p2_lora.yaml').read_text())
        for k in ('method', 'max_length'):
            self.assertEqual(base[k], p2[k])


if __name__ == '__main__':
    unittest.main()

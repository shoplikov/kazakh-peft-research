"""CPU-only tests: split determinism, prompts, metric functions, bootstrap, run-record schema."""
import random
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts' / 'eval'))

import common  # noqa: E402
import metrics as M  # noqa: E402
import mc  # noqa: E402
import prepare_data  # noqa: E402

RECORD_CONTRACT = ['run_id', 'seed', 'model_id', 'base_revision', 'dataset_revision', 'method',
                   'trainable_params', 'total_params', 'train_tokens', 'walltime_s', 'gpu_peak_allocated_gb',
                   'gpu_peak_reserved_gb', 'tokens_per_s', 'metrics', 'git_commit', 'package_versions',
                   'hardware', 'eval_manifest_sha256']


def fake_rows(n):
    rng = random.Random(0)
    return [{'instruction': f'сұрақ {i} ' + ' '.join(rng.choice('абвгд') for _ in range(5)),
             'input': '', 'output': f'жауап {i}', '_row': i} for i in range(n)]


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.orig = (common.N_VAL, common.N_TEST, common.N_TRAIN)
        prepare_data.N_VAL, prepare_data.N_TEST, prepare_data.N_TRAIN = 10, 10, 50

    def tearDown(self):
        prepare_data.N_VAL, prepare_data.N_TEST, prepare_data.N_TRAIN = self.orig

    def test_split_is_deterministic_and_disjoint(self):
        rows = fake_rows(200)
        a, b = prepare_data.split(rows), prepare_data.split(list(reversed(rows)))
        for name in ('train', 'val', 'test'):
            self.assertEqual([r['_row'] for r in a[name]], [r['_row'] for r in b[name]])
        held = {common.instruction_hash(r['instruction']) for r in a['val'] + a['test']}
        self.assertFalse(held & {common.instruction_hash(r['instruction']) for r in a['train']})

    def test_exact_dedup_ignores_case_and_space(self):
        rows = [{'instruction': 'Сәлем', 'input': '', 'output': 'Иә'},
                {'instruction': '  сәлем ', 'input': '', 'output': 'иә'}]
        self.assertEqual(prepare_data.exact_dedup(rows)[1], 1)


class PromptTest(unittest.TestCase):
    def test_user_turn(self):
        self.assertEqual(common.user_turn({'instruction': 'A ', 'input': ' B'}), 'A\n\nB')
        self.assertEqual(common.user_turn({'instruction': 'A', 'input': ''}), 'A')

    def test_kazmmlu_prompt_skips_empty_option(self):
        item = {'subject': 'Law', 'question': 'Q?', 'options': ['a', 'b', 'c', 'd', ''], 'answer': 'B'}
        prompt, shown = mc.kazmmlu_prompt(item)
        self.assertEqual(shown, 'ABCD')
        self.assertTrue(prompt.startswith('Бұл Орта Мектеп деңгейіне арналған Заң сұрағы.'))
        self.assertTrue(prompt.endswith('D. d\nЖауап:'))
        self.assertNotIn('E.', prompt)


class MetricTest(unittest.TestCase):
    def test_chrf_stats_match_sacrebleu_corpus_score(self):
        from sacrebleu.metrics import CHRF
        hyps = ['the cat sat on the mat', 'a dog barked', '']
        refs = ['the cat is on the mat', 'the dog barked loudly', 'nothing here']
        for wo in (0, 2):
            stats, sig = M.chrf_stats(hyps, refs, wo)
            self.assertAlmostEqual(M.chrf_from_stats(stats, wo), CHRF(word_order=wo).corpus_score(hyps, [refs]).score)
            self.assertIn('nw:%d' % wo, sig)

    def test_degenerate_loop(self):
        self.assertEqual(M.degenerate_loop('бір екі үш төрт ' * 5, False), 1)
        self.assertEqual(M.degenerate_loop('бір екі үш төрт ' * 5, True), 0)
        self.assertEqual(M.degenerate_loop(' '.join(str(i) for i in range(40)), False), 0)

    def test_cyrillic_words(self):
        self.assertEqual(M.cyrillic_words('Қазақстан 2024 жылы, hello мектеп-интернат!'),
                         ['Қазақстан', 'жылы', 'мектеп', 'интернат'])

    def test_kazakh_letter(self):
        self.assertTrue(M.has_kazakh_letter('мұғалім'))
        self.assertFalse(M.has_kazakh_letter('учитель'))

    def test_lcb_lpr_aggregation(self):
        rows = [{'source': 'aya', 'language': 'en', 'pass': 1}, {'source': 'aya', 'language': 'en', 'pass': 0},
                {'source': 'okapi', 'language': 'en', 'pass': 1}, {'source': 'okapi', 'language': 'en', 'pass': None},
                {'source': 'dolly', 'language': 'ru', 'pass': 0}]
        out = M.lcb_lpr(rows)
        self.assertAlmostEqual(out['lpr_by_lang']['en'], (0.5 + 1.0) / 2)
        self.assertAlmostEqual(out['lpr'], (0.75 + 0.0) / 2)
        self.assertEqual(out['skipped'], 1)

    def test_lcb_normalize(self):
        self.assertEqual(M._lcb_normalize('Hello, world!\nQ: next'), 'Hello world')


class RunNameTest(unittest.TestCase):
    def test_lr_tag_keeps_existing_names_and_never_rounds(self):
        import train_sft
        self.assertEqual([train_sft.lr_tag(x) for x in (5e-5, 1e-4, 2e-4, 5e-4, 1e-3)],
                         ['5e-5', '1e-4', '2e-4', '5e-4', '1e-3'])
        self.assertEqual(train_sft.lr_tag(2.5e-5), '2.5e-5')
        self.assertEqual(train_sft.lr_tag(2e-3), '2e-3')

    def test_run_name_p1_unchanged_and_p2_data_prefix(self):
        import train_sft
        cfg = {'model': '0.6b', 'method': 'lora', 'rank': 16, 'lr': 2e-3, 'seed': 1}
        self.assertEqual(train_sft.run_name(cfg), 'p1-0.6b-lora-r16-lr2e-3-s1')
        self.assertEqual(train_sft.train_file(cfg), train_sft.PROCESSED / 'train.jsonl')
        cfg['data'] = 'native_replay'
        self.assertEqual(train_sft.run_name(cfg), 'p2-0.6b-native_replay-lora-r16-lr2e-3-s1')
        self.assertEqual(train_sft.train_file(cfg).parts[-3:], ('p2', 'native_replay', 'train.jsonl'))
        with self.assertRaises(ValueError):
            train_sft.train_file({**cfg, 'data': '../x'})


class BootstrapTest(unittest.TestCase):
    def test_identical_systems_give_zero(self):
        a = np.array([0, 1, 1, 0, 1] * 20)
        out = M.paired_bootstrap(a, a.copy(), M.mean_score, n=200)
        self.assertEqual((out['delta'], out['ci_low'], out['ci_high']), (0.0, 0.0, 0.0))

    def test_clear_improvement_excludes_zero(self):
        rng = np.random.default_rng(1)
        a = (rng.random(500) < 0.4).astype(int)
        b = np.maximum(a, (rng.random(500) < 0.3).astype(int))
        out = M.paired_bootstrap(a, b, M.mean_score, n=500)
        self.assertGreater(out['ci_low'], 0)
        self.assertLessEqual(out['ci_low'], out['delta'])
        self.assertLessEqual(out['delta'], out['ci_high'])

    def test_ratio_score(self):
        self.assertAlmostEqual(M.ratio_score(np.array([[1, 2], [3, 2]])), 1.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            M.paired_bootstrap(np.zeros(3), np.zeros(4), M.mean_score)


class RecordSchemaTest(unittest.TestCase):
    def test_trainer_and_untuned_records_cover_contract(self):
        train_src = (ROOT / 'scripts' / 'train_sft.py').read_text(encoding='utf-8')
        eval_src = (ROOT / 'scripts' / 'eval' / 'run_eval.py').read_text(encoding='utf-8')
        for key in RECORD_CONTRACT:
            self.assertIn(f"'{key}'", train_src, f'train_sft.py record lacks {key}')
            self.assertIn(f"'{key}'", eval_src, f'run_eval.py record lacks {key}')


class Fp32HeadTest(unittest.TestCase):
    """Tiny random Qwen3 on the CPU: the float32-head scoring path equals the full model's logits."""

    def setUp(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                          tie_word_embeddings=True, max_position_embeddings=64)
        self.model = Qwen3ForCausalLM(cfg).eval()
        self.ids = torch.tensor([[5, 9, 13, 2, 7, 0], [3, 4, 8, 1, 0, 0]])
        self.mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]])

    def _scores(self, model):
        import torch
        last = self.mask.sum(1) - 1
        with torch.no_grad():
            full = model(input_ids=self.ids, attention_mask=self.mask).logits[torch.arange(2), last]
            hidden = mc._backbone(model)(input_ids=self.ids, attention_mask=self.mask).last_hidden_state
            w, b = mc._head_fp32(model)
            ours = torch.nn.functional.linear(hidden[torch.arange(2), last].float(), w, b)
        return full.float(), ours

    def test_backbone_path_matches_full_model(self):
        import torch
        full, ours = self._scores(self.model)
        self.assertTrue(torch.allclose(full, ours, atol=1e-5))

    def test_adapter_stays_active_on_backbone_path(self):
        import torch
        from peft import LoraConfig, get_peft_model
        peft_model = get_peft_model(self.model, LoraConfig(r=4, lora_alpha=8, target_modules='all-linear',
                                                           init_lora_weights=False)).eval()
        full, ours = self._scores(peft_model)
        self.assertTrue(torch.allclose(full, ours, atol=1e-5))
        with peft_model.disable_adapter():
            base_full, _ = self._scores(peft_model)
        self.assertFalse(torch.allclose(full, base_full, atol=1e-3))

    def test_fp32_head_context_restores_bf16(self):
        import torch
        model = self.model.to(torch.bfloat16)
        with torch.no_grad():
            with mc.fp32_head(model):
                inside = model(input_ids=self.ids, attention_mask=self.mask).logits
            after = model(input_ids=self.ids, attention_mask=self.mask).logits
        self.assertEqual(inside.dtype, torch.float32)
        self.assertEqual(after.dtype, torch.bfloat16)
        self.assertNotIn('forward', vars(model.get_output_embeddings()))


class UntunedRecordTest(unittest.TestCase):
    def test_rescoring_an_untuned_base_keeps_other_metrics(self):
        import tempfile
        from types import SimpleNamespace
        import run_eval
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'p1-0.6b-untuned').mkdir()
            old = {'run_id': 'p1-0.6b-untuned', 'metrics': {'heldout': {'chrfpp': 1.0}}}
            (root / 'p1-0.6b-untuned' / 'run_record.json').write_text(__import__('json').dumps(old))
            args = SimpleNamespace(run=None, base='0.6b', tag='', out_root=root, limit=None)
            _, _, record = run_eval.make_record(args, {'method': 'untuned'})
            self.assertEqual(record['metrics'], {'heldout': {'chrfpp': 1.0}})


class DecodeSettings(unittest.TestCase):
    def test_greedy_is_the_default_and_card_follows_the_model_card(self):
        import importlib
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'eval'))
        gen = importlib.import_module('gen')
        self.assertEqual(gen.decode_kwargs('greedy')['do_sample'], False)
        self.assertEqual(gen.decode_kwargs('card'), {'do_sample': True, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20})
        with self.assertRaises(ValueError):
            gen.decode_kwargs('beam')


if __name__ == '__main__':
    unittest.main()

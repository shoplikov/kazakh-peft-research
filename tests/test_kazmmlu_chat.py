import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts' / 'eval'))


def tokenizer_or_none():
    try:
        from transformers import AutoTokenizer
        from common import load_models
        pin = load_models()['0.6b']
        return AutoTokenizer.from_pretrained(pin['model_id'], revision=pin['revision'], local_files_only=True)
    except Exception:
        return None


class KazmmluChat(unittest.TestCase):
    def setUp(self):
        self.tok = tokenizer_or_none()
        if self.tok is None:
            self.skipTest('Qwen3 tokenizer not in the local cache')

    def test_letter_ids_single_and_distinct(self):
        import mc
        spaced, bare = mc.letter_token_ids(self.tok), mc.letter_token_ids(self.tok, space=False)
        self.assertEqual(len(set(bare.values())), len(mc.LETTERS))
        self.assertTrue(all(spaced[c] != bare[c] for c in mc.LETTERS))

    def test_chat_prompt_ends_at_assistant_turn(self):
        import mc
        from common import chat_prompt
        prompt, shown = mc.kazmmlu_prompt({'subject': 'Law', 'question': 'Q?', 'options': ['a', 'b', '', 'd']})
        text = chat_prompt(self.tok, prompt)
        self.assertIn(prompt, text)
        self.assertTrue(text.rstrip().endswith('</think>') or text.endswith('assistant\n'))
        self.assertEqual(shown, 'ABD')


if __name__ == '__main__':
    unittest.main()

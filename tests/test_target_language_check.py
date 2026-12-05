import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import target_language_check as T  # noqa: E402


class TranslationRequest(unittest.TestCase):
    def test_translate_into_english(self):
        self.assertTrue(T.asks_translation('Берілген сөйлемді ағылшын тіліне аударыңыз.'))
        self.assertTrue(T.asks_translation('«Bonjour» аудармасын ағылшын тіліне аударыңыз.'))
        self.assertTrue(T.asks_translation('Келесі мәтінді француз тілінен ағылшын тіліне ауыстырыңыз.'))

    def test_not_translation(self):
        self.assertFalse(T.asks_translation('Чарльз Диккенс ағылшын тіліне қандай үлес қосты?'))
        self.assertFalse(T.asks_translation('«Маған ағылшын тіліне үйренуді ұнатамын» деген сөйлемді аударыңыз.'))
        self.assertFalse(T.asks_translation('Мәтінді ағылшын тілінен аударыңыз.'))  # from English

    def test_check_counts(self):
        rows = [{'instruction': 'Сөйлемді ағылшын тіліне аударыңыз.', 'output': 'Сәлем'},
                {'instruction': 'Диккенс ағылшын тіліне қандай үлес қосты?', 'output': 'Ол...'},
                {'instruction': 'Translate to English.', 'output': 'Hello there'}]
        out = T.check(rows)
        self.assertEqual(out['into_English'], 3)
        self.assertEqual(out['translate_into_English'], 2)
        self.assertEqual(out['translate_into_English_target_script'], {'cyrillic': 1, 'latin': 1})


if __name__ == '__main__':
    unittest.main()

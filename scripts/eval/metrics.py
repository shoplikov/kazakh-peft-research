"""Metric functions for Paper 1 (Evaluation Protocol -> "Paper 1 evaluation suite").

Every corpus-level metric is computed from per-item sufficient statistics, so the paired bootstrap
resamples items and re-aggregates exactly as the full-corpus metric does:
- chrF / chrF++: sacrebleu's per-segment n-gram statistics, summed, then sacrebleu's own F-score.
- Apertium acceptance: (accepted tokens, tokens) per answer, summed (a micro average over tokens).
- Accuracy, fidelity, truncation: per-item 0/1, averaged.
- LPR: Language Confusion Benchmark definition (compute_metrics.py at commit 0cfdbb4a), see lcb_lpr.
"""
from __future__ import annotations

import re
import string
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CACHE, KAZAKH_LETTERS  # noqa: E402

GLOTLID_PATH = CACHE / 'glotlid' / 'model_v3.bin'
LID176_PATH = CACHE / 'fasttext' / 'lid.176.bin'
APERTIUM_PATH = CACHE / 'apertium' / 'kaz.automorf.hfst'
N_BOOT = 1000
BOOT_SEED = 20261031


# ---------- chrF / chrF++ ----------

def chrf_metric(word_order: int):
    from sacrebleu.metrics import CHRF
    return CHRF(word_order=word_order)


def chrf_stats(hyps: list[str], refs: list[str], word_order: int) -> tuple[np.ndarray, str]:
    """Per-segment sacrebleu statistics (rows) and the metric signature."""
    metric = chrf_metric(word_order)
    stats = metric._extract_corpus_statistics(hyps, [refs])
    return np.asarray(stats, dtype=np.int64), str(metric.get_signature())


def chrf_from_stats(stats: np.ndarray, word_order: int) -> float:
    metric = chrf_metric(word_order)
    return float(metric._compute_score_from_stats(stats.sum(axis=0).tolist()).score)


# ---------- language identification ----------

@lru_cache(maxsize=None)
def _fasttext(path: str):
    import fasttext
    return fasttext.load_model(path)


def glotlid_label(text: str) -> str:
    text = ' '.join(text.split())
    if not text:
        return 'empty'
    (label,), _ = _fasttext(str(GLOTLID_PATH)).predict(text)
    return label.removeprefix('__label__')


def has_kazakh_letter(text: str) -> bool:
    return any(ch in KAZAKH_LETTERS for ch in text)


# ---------- Language Confusion Benchmark LPR (verbatim logic of LCB compute_metrics.py) ----------

def _lcb_normalize(text: str) -> str:
    text = text.split('\nQ:')[0].strip()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.replace('—', ' ')
    text = text.replace('،', '')
    return text


def _lcb_langid(line: str) -> str:
    (label,), score = _fasttext(str(LID176_PATH)).predict(line)
    return label.removeprefix('__label__') if score > 0.3 else 'unknown'


def lcb_line_pass(completion: str, lang: str) -> int | None:
    """1 if every line of >= 5 whitespace tokens is identified as `lang`; 0 otherwise; None if skipped."""
    lines = [line for line in _lcb_normalize(completion).split('\n') if len(line.split()) >= 5]
    if not lines:
        return None
    return int(all(_lcb_langid(line) == lang for line in lines))


def lcb_lpr(rows: list[dict]) -> dict:
    """rows: {'source', 'language', 'pass'}. LPR per (source, lang), averaged per language, then overall."""
    groups: dict[tuple[str, str], list[int]] = {}
    for r in rows:
        groups.setdefault((r['source'], r['language']), [])
        if r['pass'] is not None:
            groups[(r['source'], r['language'])].append(r['pass'])
    per_group = {f'{s}/{l}': (sum(v) / len(v) if v else 1.0) for (s, l), v in sorted(groups.items())}
    per_lang: dict[str, list[float]] = {}
    for (s, l), v in groups.items():
        per_lang.setdefault(l, []).append(sum(v) / len(v) if v else 1.0)
    lang_avg = {l: sum(v) / len(v) for l, v in sorted(per_lang.items())}
    return {'lpr': sum(lang_avg.values()) / len(lang_avg), 'lpr_by_lang': lang_avg, 'lpr_by_set': per_group,
            'skipped': sum(1 for r in rows if r['pass'] is None)}


# ---------- Apertium-kaz analyzer acceptance ----------

_WORD = re.compile(r'[^\W\d_]+', re.UNICODE)


def degenerate_loop(text: str, finished: bool) -> int:
    """1 if a generation hit the token limit while stuck in a loop: it did not finish and its most
    frequent word 4-gram occurs at least 4 times. Exploratory diagnostic, fixed on 2026-11-26 from the
    untuned baselines, before any fine-tuned output was scored."""
    if finished:
        return 0
    words = text.split()
    if len(words) < 7:
        return 0
    counts: dict[tuple, int] = {}
    for i in range(len(words) - 3):
        g = tuple(words[i:i + 4])
        counts[g] = counts.get(g, 0) + 1
    return int(max(counts.values()) >= 4)


def cyrillic_words(text: str) -> list[str]:
    """Alphabetic word tokens written wholly in Cyrillic (U+0400-U+04FF)."""
    return [w for w in _WORD.findall(text) if all('Ѐ' <= ch <= 'ӿ' for ch in w)]


@lru_cache(maxsize=1)
def _analyzer():
    import hfst
    stream = hfst.HfstInputStream(str(APERTIUM_PATH))
    return stream.read()


@lru_cache(maxsize=2**20)
def accepted(word: str) -> bool:
    """A token is accepted if the analyzer returns an analysis for it as written, lower-cased or capitalized
    (the analyzer stores proper nouns capitalized and does not analyze sentence-initial capitals otherwise)."""
    analyzer = _analyzer()
    return any(analyzer.lookup(form) for form in dict.fromkeys((word, word.lower(), word.capitalize())))


def apertium_counts(text: str) -> tuple[int, int]:
    words = cyrillic_words(text)
    return sum(accepted(w) for w in words), len(words)


# ---------- paired bootstrap ----------

def paired_bootstrap(a: np.ndarray, b, score, n: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Change b - a with a 95% percentile CI, resampling items with replacement.

    a holds per-item statistics for the reference system (1-D values or 2-D rows of sufficient statistics).
    b is one array of the same shape, or a list of them (the seeds of one variant); with several, the change
    is the mean over seeds of score(seed) - score(a), and every seed uses the same resampled items.
    `score` maps a statistics array to a number.
    """
    a = np.asarray(a)
    bs = [np.asarray(x) for x in (b if isinstance(b, (list, tuple)) else [b])]
    if any(len(x) != len(a) for x in bs):
        raise ValueError('paired bootstrap needs the same items in the same order')
    rng = np.random.default_rng(seed)

    def change(idx=None):
        base = score(a if idx is None else a[idx])
        return float(np.mean([score(x if idx is None else x[idx]) for x in bs])) - base

    delta = change()
    deltas = np.array([change(rng.integers(0, len(a), len(a))) for _ in range(n)])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {'delta': delta, 'ci_low': float(lo), 'ci_high': float(hi), 'n_boot': n, 'seed': seed,
            'systems': len(bs)}


def mean_score(x: np.ndarray) -> float:
    return float(np.mean(x))


def ratio_score(x: np.ndarray) -> float:
    """x rows are (numerator, denominator)."""
    s = x.sum(axis=0)
    return float(s[0] / s[1]) if s[1] else float('nan')

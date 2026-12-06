#!/usr/bin/env python3
"""Exploratory robustness checks for Paper 1 on existing predictions (not pre-registered; review 2026-12-06).

No model is run. Subcommands (each prints a Markdown table and writes results/summary/robust_<name>.csv):

  letters   Is the multiple-choice fall a shift of the option-letter prior? For KazMMLU and Belebele kk/ru/en:
            the largest predicted-option share, and accuracy after removing each model's own option prior
            (subtract the model's mean log-probability of each option over the benchmark, then argmax).
  seedt     Do the claim-rule hits survive seed variance? For each of the 160 registered tests, a t interval
            over the three per-seed changes (mean +- t(0.975, 2) * SD / sqrt(3)); counts hits whose interval
            still excludes zero. The registered interval resamples items only.
  equiv     For the "stays within" predictions (P1a: KazMMLU +-2; P4a: Belebele-ru/en +-1): is the registered
            item-bootstrap interval wholly beyond the band, wholly inside it, or neither?
  pairs     Variant against variant with an item-paired bootstrap (same resampled items for both variants,
            seed means), at the selected rates and at 5e-4, 0.6B and 1.7B.
  nonloop   FLORES+ en->kk chrF++ on the sentences where neither the untuned nor the tuned output loops.
  lcbdir    Which language carries the LPR loss? LPR on the Russian and on the English LCB prompts, and the
            script of the answers: Russian prompts answered with Kazakh-specific letters or in Latin script,
            English prompts answered in Cyrillic (script counts, no language identifier).
  fidlen    Is the Kazakh-fidelity fall an artifact of short answers? Fidelity on the held-out items whose
            reference has 10 or more words (a fixed item subset), on answers of 5 or more words, and the
            answer length, untuned against tuned.

Scores, counts and ids only.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'eval'))
import compare_runs as C  # noqa: E402
import metrics as M  # noqa: E402
from common import read_jsonl  # noqa: E402

T_975_DF2 = 4.302652729911275
SIZES = ('0.6b', '1.7b', '4b')
METHODS = ('lora', 'rslora', 'dora', 'qlora')
SEED = 20261206


LONG_REF, SHORT_HYP = 10, 5  # words: a reference that asks for prose; an answer too short to identify


def selected_lr(method: str) -> float:
    return 5e-4 if method == 'rslora' else 2e-3


def groups(recs: dict) -> dict:
    """(size, method, rank, lr) -> run ids sorted by seed."""
    out: dict = {}
    for rid, rec in recs.items():
        if rec['method'].startswith('untuned'):
            continue
        out.setdefault((rec['model_key'], rec['method'], rec.get('rank'), float(rec['lr'])), []).append(rid)
    return {k: sorted(v, key=lambda r: recs[r].get('seed') or 0) for k, v in out.items()}


def is_selected(key) -> bool:
    size, method, rank, lr = key
    return abs(lr - selected_lr(method)) < 1e-12


def label(key) -> str:
    size, method, rank, lr = key
    return f'{size} {method} r{rank} {lr:g}'


# ---------- letters ----------

def option_matrix(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """(log-probabilities, items x options, NaN where an option does not exist; gold index)."""
    if 'logprobs' in rows[0]:
        letters = 'ABCDE'
        lp = np.full((len(rows), 5), np.nan)
        for i, r in enumerate(rows):
            for k, v in r['logprobs'].items():
                lp[i, letters.index(k)] = v
        gold = np.array([letters.index(r['answer']) for r in rows])
    else:
        lp = np.array([r['loglik'] for r in rows], dtype=float)
        gold = np.array([r['target'] for r in rows])
    return lp, gold


def prior_free_accuracy(lp: np.ndarray, gold: np.ndarray) -> float:
    """Accuracy after subtracting the model's mean log-probability of each option over the benchmark."""
    centered = lp - np.nanmean(lp, axis=0, keepdims=True)
    return float(np.mean(np.nanargmax(centered, axis=1) == gold))


def letter_summary(rows: list[dict]) -> dict:
    lp, gold = option_matrix(rows)
    pred = np.nanargmax(lp, axis=1)
    shares = np.bincount(pred, minlength=lp.shape[1]) / len(pred)
    gold_shares = np.bincount(gold, minlength=lp.shape[1]) / len(gold)
    return {'acc': float(np.mean(pred == gold)), 'acc_prior_free': prior_free_accuracy(lp, gold),
            'max_pred_share': float(shares.max()), 'max_gold_share': float(gold_shares.max()),
            'tvd_pred_gold': float(0.5 * np.abs(shares - gold_shares).sum())}


def cmd_letters(recs, grp, args) -> list[dict]:
    out = []
    tasks = ('kazmmlu', 'belebele_kk', 'belebele_ru', 'belebele_en')
    for size in SIZES:
        base_dir = recs[f'p1-{size}-untuned']['_dir']
        base = {t: letter_summary(read_jsonl(base_dir / 'predictions' / f'{t}.jsonl')) for t in tasks}
        for t in tasks:
            out.append({'size': size, 'config': 'untuned', 'task': t, **{k: round(100 * v, 2) for k, v in base[t].items()}})
        for key, rids in sorted(grp.items(), key=lambda kv: str(kv[0])):
            if key[0] != size or not (is_selected(key) or (key[1] == 'lora' and key[2] == 16)):
                continue
            for t in tasks:
                per = [letter_summary(read_jsonl(recs[r]['_dir'] / 'predictions' / f'{t}.jsonl')) for r in rids]
                row = {k: round(100 * st.mean(p[k] for p in per), 2) for k in per[0]}
                row['delta_acc'] = round(row['acc'] - 100 * base[t]['acc'], 2)
                row['delta_acc_prior_free'] = round(row['acc_prior_free'] - 100 * base[t]['acc_prior_free'], 2)
                out.append({'size': size, 'config': label(key), 'task': t, **row})
    print('| size | config | task | acc | prior-free acc | change | prior-free change | largest predicted share | largest gold share |')
    print('|---|---|---|---|---|---|---|---|---|')
    for r in out:
        print(f"| {r['size']} | {r['config']} | {r['task']} | {r['acc']:.1f} | {r['acc_prior_free']:.1f} | "
              f"{r.get('delta_acc', '')} | {r.get('delta_acc_prior_free', '')} | {r['max_pred_share']:.1f} | {r['max_gold_share']:.1f} |")
    return out


# ---------- seedt ----------

def cmd_seedt(recs, grp, args) -> list[dict]:
    ref_rate = json.loads((C.RESULTS / 'reference' / 'apertium_flores_kk_refs.json').read_text())['rate']
    import csv
    variants = {(r['model_key'], r['method'], int(r['rank']), float(r['lr']), r['metric']): r
                for r in csv.DictReader((C.RESULTS / 'summary' / 'variants.csv').open())}
    out = []
    for key, rids in sorted(grp.items(), key=lambda kv: str(kv[0])):
        if not is_selected(key):
            continue
        base_dir = recs[f'p1-{key[0]}-untuned']['_dir']
        for metric, spec in C.METRICS.items():
            if spec[3] is None:
                continue
            base = C.item_stats(base_dir, metric, ref_rate)
            changes = []
            for r in rids:
                s = C.item_stats(recs[r]['_dir'], metric, ref_rate)
                changes.append(s[2](s[1]) - base[2](base[1]))
            mean, sd = st.mean(changes), st.stdev(changes)
            half = T_975_DF2 * sd / len(changes) ** 0.5
            v = variants[(key[0], key[1], int(key[2]), key[3], metric)]
            out.append({'size': key[0], 'method': key[1], 'rank': key[2], 'lr': key[3], 'metric': metric,
                        'delta': round(mean, 3), 'seed_sd': round(sd, 3), 't_low': round(mean - half, 3),
                        't_high': round(mean + half, 3), 'claim_rule_met': v['claim_rule_met'] == 'True',
                        'boot_low': round(float(v['ci_low']), 3), 'boot_high': round(float(v['ci_high']), 3),
                        't_excludes_zero': (mean - half > 0) or (mean + half < 0)})
    hits = [r for r in out if r['claim_rule_met']]
    kept = [r for r in hits if r['t_excludes_zero']]
    print(f'registered tests: {len(out)}; claim-rule hits: {len(hits)}; hits whose seed t interval excludes zero: {len(kept)}')
    print('\n| metric | hits | still exclude zero |\n|---|---|---|')
    for m in sorted({r['metric'] for r in out}):
        h = [r for r in hits if r['metric'] == m]
        print(f"| {m} | {len(h)} | {sum(r['t_excludes_zero'] for r in h)} |")
    print('\nhits lost under the seed t interval:')
    for r in hits:
        if not r['t_excludes_zero']:
            print(f"- {r['size']} {r['method']} r{r['rank']} {r['metric']}: {r['delta']:+.2f}, seed SD {r['seed_sd']:.2f}, t interval [{r['t_low']:+.2f}, {r['t_high']:+.2f}]")
    return out


# ---------- equiv ----------

def cmd_equiv(recs, grp, args) -> list[dict]:
    import csv
    bands = {'kazmmlu_acc': 2.0, 'belebele_kk_acc': 2.0, 'belebele_ru_acc': 1.0, 'belebele_en_acc': 1.0}
    out = []
    for r in csv.DictReader((C.RESULTS / 'summary' / 'variants.csv').open()):
        key = (r['model_key'], r['method'], int(r['rank']), float(r['lr']))
        if r['metric'] not in bands or not is_selected(key):
            continue
        band, lo, hi = bands[r['metric']], float(r['ci_low']), float(r['ci_high'])
        cls = 'beyond' if (hi < -band or lo > band) else 'inside' if (lo > -band and hi < band) else 'inconclusive'
        out.append({'size': key[0], 'method': key[1], 'rank': key[2], 'metric': r['metric'], 'band': band,
                    'delta': round(float(r['delta']), 2), 'ci_low': round(lo, 2), 'ci_high': round(hi, 2), 'class': cls})
    print('| metric | band | wholly beyond | wholly inside | inconclusive |\n|---|---|---|---|---|')
    for m, band in bands.items():
        rows = [r for r in out if r['metric'] == m]
        print(f"| {m} | {band:g} | " + ' | '.join(str(sum(r['class'] == c for r in rows)) for c in ('beyond', 'inside', 'inconclusive')) + ' |')
    half = {m: st.median((r['ci_high'] - r['ci_low']) / 2 for r in out if r['metric'] == m) for m in bands}
    print('\nmedian half-width of the registered interval: ' + ', '.join(f'{m} {v:.1f}' for m, v in half.items()))
    return out


# ---------- pairs ----------

def cmd_pairs(recs, grp, args) -> list[dict]:
    ref_rate = json.loads((C.RESULTS / 'reference' / 'apertium_flores_kk_refs.json').read_text())['rate']
    metrics = [m for m, spec in C.METRICS.items() if spec[3] is not None]
    out = []
    for size in ('0.6b', '1.7b'):
        for setting, lr_of in (('selected', selected_lr), ('5e-4', lambda m: 5e-4)):
            keys = {m: (size, m, 16, lr_of(m)) for m in METHODS}
            if any(k not in grp for k in keys.values()):
                continue
            for metric in metrics:
                stats = {m: [C.item_stats(recs[r]['_dir'], metric, ref_rate) for r in grp[k]] for m, k in keys.items()}
                score = stats['lora'][0][2]
                n = len(stats['lora'][0][1])
                rng = np.random.default_rng(SEED)
                idxs = [rng.integers(0, n, n) for _ in range(args.n_boot)]

                def mean_score(m, idx=None):
                    return float(np.mean([score(s[1] if idx is None else s[1][idx]) for s in stats[m]]))
                full = {m: mean_score(m) for m in METHODS}
                boots = {m: np.array([mean_score(m, idx) for idx in idxs]) for m in METHODS}
                for a, b in itertools.combinations(METHODS, 2):
                    d = boots[a] - boots[b]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    out.append({'size': size, 'rates': setting, 'metric': metric, 'a': a, 'b': b,
                                'diff': round(full[a] - full[b], 2), 'ci_low': round(float(lo), 2),
                                'ci_high': round(float(hi), 2), 'excludes_zero': bool(lo > 0 or hi < 0)})
    print('| size | rates | metric | pairs whose interval excludes zero (a - b) |\n|---|---|---|---|')
    for size, setting, metric in sorted({(r['size'], r['rates'], r['metric']) for r in out}):
        rows = [r for r in out if (r['size'], r['rates'], r['metric']) == (size, setting, metric) and r['excludes_zero']]
        txt = '; '.join(f"{r['a']}-{r['b']} {r['diff']:+.1f} [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]" for r in rows)
        print(f'| {size} | {setting} | {metric} | {txt or "none"} |')
    return out


# ---------- nonloop ----------

def cmd_nonloop(recs, grp, args) -> list[dict]:
    out = []
    for size in SIZES:
        base = read_jsonl(recs[f'p1-{size}-untuned']['_dir'] / 'predictions' / 'flores_en_kk.jsonl')
        base_loop = np.array([M.degenerate_loop(r['hyp'], r['finished']) for r in base])
        for key, rids in sorted(grp.items(), key=lambda kv: str(kv[0])):
            if key[0] != size or key[2] != 16 or not (is_selected(key) or key[1] == 'lora'):
                continue
            per = []
            for r in rids:
                rows = read_jsonl(recs[r]['_dir'] / 'predictions' / 'flores_en_kk.jsonl')
                if [x['id'] for x in rows] != [x['id'] for x in base]:
                    raise RuntimeError('item ids differ')
                loop = np.array([M.degenerate_loop(x['hyp'], x['finished']) for x in rows])
                keep = np.where((loop == 0) & (base_loop == 0))[0]
                if len(keep) < 20:
                    continue
                refs = [rows[i]['ref'] for i in keep]
                tuned, _ = M.chrf_stats([rows[i]['hyp'] for i in keep], refs, 2)
                untuned, _ = M.chrf_stats([base[i]['hyp'] for i in keep], refs, 2)
                per.append((len(keep), M.chrf_from_stats(untuned, 2), M.chrf_from_stats(tuned, 2), 100 * loop.mean()))
            if not per:
                continue
            out.append({'size': size, 'config': label(key), 'seeds': len(per),
                        'n_both_finish': round(st.mean(p[0] for p in per), 1),
                        'untuned_chrfpp': round(st.mean(p[1] for p in per), 2),
                        'tuned_chrfpp': round(st.mean(p[2] for p in per), 2),
                        'gain': round(st.mean(p[2] - p[1] for p in per), 2),
                        'gain_min': round(min(p[2] - p[1] for p in per), 2), 'gain_max': round(max(p[2] - p[1] for p in per), 2),
                        'tuned_loop_rate': round(st.mean(p[3] for p in per), 1), 'untuned_loop_rate': round(100 * base_loop.mean(), 1)})
    print('| size | config | sentences where neither loops (mean of seeds, of 1,012) | untuned chrF++ | tuned chrF++ | gain (seed range) |\n|---|---|---|---|---|---|')
    for r in out:
        print(f"| {r['size']} | {r['config']} | {r['n_both_finish']} | {r['untuned_chrfpp']} | {r['tuned_chrfpp']} | {r['gain']:+.2f} ({r['gain_min']:+.2f} to {r['gain_max']:+.2f}) |")
    return out


def cmd_fidlen(recs, grp, args) -> list[dict]:
    """Is the Kazakh-fidelity fall an artifact of short answers? Held-out instructions, rank 16."""
    out = []
    for size in SIZES:
        base = read_jsonl(recs[f'p1-{size}-untuned']['_dir'] / 'predictions' / 'heldout.jsonl')
        long_ref = np.array([len(r['ref'].split()) >= LONG_REF for r in base])

        def summary(rows):
            kaz = np.array([r['glotlid'] == 'kaz_Cyrl' for r in rows])
            words = np.array([len(r['hyp'].split()) for r in rows])
            return (100 * kaz.mean(), 100 * kaz[long_ref].mean(), float(np.median(words)),
                    100 * (words < SHORT_HYP).mean(), 100 * kaz[words >= SHORT_HYP].mean())
        b = summary(base)
        out.append({'size': size, 'config': 'untuned', 'seeds': 1, 'fidelity_all': round(b[0], 1),
                    'fidelity_long_ref': round(b[1], 1), 'n_long_ref': int(long_ref.sum()),
                    'median_answer_words': b[2], 'short_answer_share': round(b[3], 1),
                    'fidelity_answers_not_short': round(b[4], 1)})
        for key, rids in sorted(grp.items(), key=lambda kv: str(kv[0])):
            if key[0] != size or key[2] != 16 or not (is_selected(key) or key[1] == 'lora'):
                continue
            per = []
            for r in rids:
                rows = read_jsonl(recs[r]['_dir'] / 'predictions' / 'heldout.jsonl')
                if [x['id'] for x in rows] != [x['id'] for x in base]:
                    raise RuntimeError('item ids differ')
                per.append(summary(rows))
            m = [st.mean(x[i] for x in per) for i in range(5)]
            out.append({'size': size, 'config': label(key), 'seeds': len(per), 'fidelity_all': round(m[0], 1),
                        'fidelity_long_ref': round(m[1], 1), 'n_long_ref': int(long_ref.sum()),
                        'median_answer_words': round(m[2], 1), 'short_answer_share': round(m[3], 1),
                        'fidelity_answers_not_short': round(m[4], 1)})
    print(f'| size | config | fidelity, all 500 | fidelity, items with a reference of {LONG_REF}+ words (n) | median answer words | '
          f'answers under {SHORT_HYP} words (%) | fidelity, answers of {SHORT_HYP}+ words |\n|---|---|---|---|---|---|---|')
    for r in out:
        print(f"| {r['size']} | {r['config']} | {r['fidelity_all']} | {r['fidelity_long_ref']} ({r['n_long_ref']}) | "
              f"{r['median_answer_words']} | {r['short_answer_share']} | {r['fidelity_answers_not_short']} |")
    return out


def cmd_lcbdir(recs, grp, args) -> list[dict]:
    """Which language carries the LPR loss, and in which language do the confused answers come out?"""
    import en_control as E
    out = []

    def own(rid, metric):
        _, arr, score = E.own_stats(recs[rid]['_dir'], metric)
        return score(arr)
    for size in SIZES:
        u = f'p1-{size}-untuned'
        out.append({'size': size, 'config': 'untuned', 'seeds': 1, 'lpr_ru': round(own(u, 'lcb_ru_lpr'), 1),
                    'lpr_en': round(own(u, 'lcb_en_lpr'), 1), 'lpr_pooled_over_sources': True,
                    **{m[4:]: round(own(u, m), 1) for m in E.OWN[2:]}})
        for key, rids in sorted(grp.items(), key=lambda kv: str(kv[0])):
            if key[0] != size or not (is_selected(key) or (key[1] == 'lora' and key[2] == 16)):
                continue
            by = [recs[r]['metrics']['lcb']['lpr_by_lang'] for r in rids]  # the registered per-language LPR
            out.append({'size': size, 'config': label(key), 'seeds': len(rids),
                        'lpr_ru': round(100 * st.mean(b['ru'] for b in by), 1),
                        'lpr_en': round(100 * st.mean(b['en'] for b in by), 1), 'lpr_pooled_over_sources': False,
                        **{m[4:]: round(st.mean(own(r, m) for r in rids), 1) for m in E.OWN[2:]}})
    print('| size | config | LPR, Russian prompts | LPR, English prompts | Russian prompts answered with Kazakh letters (%) | '
          'Russian prompts answered in Latin script (%) | English prompts answered in Cyrillic (%) |\n|---|---|---|---|---|---|---|')
    for r in out:
        print(f"| {r['size']} | {r['config']} | {r['lpr_ru']} | {r['lpr_en']} | {r['ru_kazakh']} | {r['ru_latin']} | {r['en_cyrillic']} |")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('check', choices=['letters', 'seedt', 'equiv', 'pairs', 'nonloop', 'fidlen', 'lcbdir'])
    ap.add_argument('--n-boot', type=int, default=1000)
    args = ap.parse_args()
    recs = C.load_records(C.RESULTS)
    grp = groups(recs)
    rows = {'letters': cmd_letters, 'seedt': cmd_seedt, 'equiv': cmd_equiv, 'pairs': cmd_pairs,
            'nonloop': cmd_nonloop, 'fidlen': cmd_fidlen, 'lcbdir': cmd_lcbdir}[args.check](recs, grp, args)
    C.write_csv(C.RESULTS / 'summary' / f'robust_{args.check}.csv', rows)


if __name__ == '__main__':
    main()

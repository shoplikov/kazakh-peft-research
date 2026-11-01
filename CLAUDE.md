# CLAUDE.md: kazakh-peft-research (experiment code)

Code for the experiments of the master's thesis on PEFT for Kazakh. The research design, hypotheses and paper live in the Obsidian vault `~/Notes/Thesis` (see its `CLAUDE.md`). **The vault is the spec; this repo implements it.** Read these vault notes before changing experiment code:
- `~/Notes/Thesis/3 Methods and Data/Evaluation Protocol.md` → "Paper 1 evaluation suite" (benchmarks, metrics, statistics, run record contract)
- `~/Notes/Thesis/4 Experiments/P1-*.md` (experiment designs: B0 baselines, M1 method comparison, R1 rank sweep, S1 4B scale, A1 tokenizer fertility)
- `~/Notes/Thesis/1 Research Design/Hypotheses.md` (pre-registered P1a, P1b, P2–P5)

## Paper 1 in one paragraph
Qwen3 0.6B/1.7B (post-trained, thinking off) and Qwen3-4B-Instruct-2507, instruction-tuned on a fixed 20k subset of `AmanMussa/kazakh-instruction-v2` with LoRA, rsLoRA, DoRA and QLoRA (r = 16, all-linear, 1 epoch, effective batch 32, cosine schedule, learning rate picked per variant on validation from {5e-5, 1e-4, 2e-4, 5e-4, 1e-3}, extended by one step if the best value sits at an end), 3 seeds. All fixed settings (optimizer, truncation, field mapping, deduplication, split rule) are in the vault note `4 Experiments/P1-M1 Method comparison.md` → "Setup (fixed for every run)". Evaluated on KazMMLU-kk (knowledge), Belebele kk/ru/en (reading, retention), FLORES+ en→kk and kk→en (chrF++), held-out instructions (chrF), GlotLID language fidelity, Language Confusion Benchmark LPR on ru/en prompts, Apertium-kaz acceptance rate, truncation rate, and cost (params, peak VRAM, GPU-hours). Submission target: IEEE SIST 2027, 2026-12-20.

## Work list (in order; tick in the vault's Roadmap as you go)
1. **Data** `scripts/prepare_data.py`: load the training set at a pinned revision; normalize; exact and near-duplicate removal; split by instruction hash into 500 validation, 500 held-out test and a fixed 20,000-example train subset (seed-independent). Write JSONL to `data/processed/` and `data/manifest.json` (revision, counts, SHA-256 per file).
2. **Contamination** `scripts/overlap_check.py`: 13-gram overlap between the train subset and every evaluation set. Write counts only.
3. **Trainer fixes** in `scripts/train_sft.py`:
   - pin `base_revision`;
   - count non-padding training tokens and tokens/s;
   - record the git commit and evaluation manifest SHA;
   - add cosine schedule and warmup settings;
   - pass `enable_thinking=False` to the chat template;
   - check that the assistant-only loss mask is non-empty on sample batches;
   - name methods `lora | rslora | dora | qlora`;
   - write one config per variant (`configs/p1_<method>.yaml`) from the P1-M1 Setup table. The starter `sft_qlora.yaml` and `sft_smoke.yaml` predate Paper 1 (effective batch 8, no schedule); keep them for smoke tests only.
4. **Evaluation** `scripts/eval/`:
   - `mc.py`: KazMMLU-kk with its own task, because lm-evaluation-harness has none (0-shot, Kazakh prompt, log-likelihood of A–E). Belebele through lm-evaluation-harness at a pinned version (`belebele_kaz_Cyrl`, `_rus_Cyrl`, `_eng_Latn`).
   - `gen.py`: greedy generation through the chat template for FLORES+ (≤ 256 new tokens), held-out instructions (≤ 512) and LCB ru/en prompts.
   - `metrics.py`:
     - chrF and chrF++ through sacrebleu, saving the signature;
     - GlotLID `cis-lmu/glotlid` `model_v3.bin`, plus the Kazakh-letter check;
     - LPR;
     - truncation rate;
     - Apertium-kaz acceptance rate, divided by the rate on the FLORES+ Kazakh references;
     - paired bootstrap 95% CIs with 1,000 resamples.
   - Save per-item predictions for every run.
5. **Fertility** `scripts/tokenizer_probe.py` (extend): tokens per word on parallel FLORES+ devtest kaz/rus/eng, ratio to English with CIs; check that the Qwen3 sizes share one tokenizer.
6. **Aggregation** `scripts/compare_runs.py`:
   - write `results/summary/runs.csv` (one row per run);
   - write `results/summary/variants.csv` (mean ± SD per variant and scale; change versus untuned with CIs).
   - The vault's `/log-results` reads these files.
7. **Figures** `scripts/figures/`: F1 (change per metric with CIs, by variant and scale) and F2 (rank trade-off). Export PNG at 300 dpi; the vault expects them in `~/Notes/Thesis/Assets/Paper 1/`.
8. **Runbook** `scripts/aws/`: environment setup with pinned versions; `rsync` of `results/` back to the laptop.
9. **Tests** for split determinism, metric functions, bootstrap and the run-record schema. `make test` must stay green.

## Rules
- **No evaluation data in training**, ever (KazMMLU, Belebele, FLORES+, LCB). FLORES+ is gated, and its terms forbid re-hosting where crawlers can reach it. Keep FLORES+ text and model outputs on it out of git. `data/eval/`, `data/processed/` and all of `results/` are git-ignored. Commit summary CSVs only at release time, after checking that they hold scores and IDs only.
- **Pin everything:** model revisions, dataset revisions, harness version, GlotLID file, apertium-kaz version, library versions (written into each run record).
- **Same hardware** (one AWS instance type) for all Paper 1 runs; record it.
- **Model selection on validation only**, never on test scores. Learning rates are chosen once at 0.6B and reused.
- Any change to the design goes into the matching vault experiment note under "Deviations and decisions".
- Run record contract: `run_id, seed, model_id, base_revision, dataset_revision, method, trainable_params, total_params, train_tokens, walltime_s, gpu_peak_allocated_gb, gpu_peak_reserved_gb, tokens_per_s, metrics, git_commit, package_versions, hardware, eval_manifest_sha256`.

## Compute
- **Laptop:** GTX 1650 4 GB. Use it for `make test`, the data audit, the tokenizer probe and CPU smoke tests only.
- **AWS:** the user starts the instance and gives the SSH host, user and key path. Never ask for or print key contents. Suggested instance: 1× L40S 48 GB (`g6e.xlarge`) on a Deep Learning AMI with PyTorch. Install a CUDA-matched torch first, then `requirements.txt`, then freeze exact versions into `requirements.lock`.

## Commands
```bash
make test     # unit tests (CPU)
make audit    # exact-overlap audit of the example JSONL
make probe    # tokenizer probe (downloads tokenizers)
make smoke    # 2-step training smoke test (needs a CUDA GPU)
```

## Skills and tool conventions
- **`trl-training`** (`.claude/skills/`, from huggingface/skills, Apache-2.0, copied by hand; see `SOURCE.txt`) documents the current TRL trainer and config API. It describes the API, not the design. Packing, padding-free batching and Liger kernels change memory and throughput. Settle them once in the week-2 pilot, record them in the run record, and keep them identical for every variant.
- No public skill handles lm-evaluation-harness or sacrebleu well (skills scan, 2026-11-01). Use this checklist, and verify each flag against the pinned versions before relying on it:
  - **lm-evaluation-harness:**
    - load adapters with `--model hf --model_args pretrained=<base>,peft=<adapter>`;
    - choose `--apply_chat_template` once for all runs and record the choice;
    - record the few-shot count, `--seed`, `--log_samples` and `--output_path`.
  - **sacrebleu:** chrF++ is chrF with word order 2. Save the full signature string with every score.
  - **FLORES+:** sources, references and model outputs stay in `data/eval/` and `results/` (git-ignored). Only scores and item IDs go anywhere else.

## Git
Commit only when the user asks; never push or add remotes without asking. End commit messages with the attribution lines the session provides.

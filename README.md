# kazakh-peft-research

Experiment code for the thesis *Efficient Parameter Fine-Tuning Methods Using PEFT Frameworks for
Low-Resource Kazakh Language AI Models*.

**Status:** starter scaffold from the 2026-10-21 research package. The lightweight data-audit tests
pass; GPU training has **not** been executed. Research notes, literature and the paper draft live in a
separate, private Obsidian vault, where experiment notes link to commits in this repo.

## Contents

| Path | Purpose |
|---|---|
| `scripts/train_sft.py` | Baseline parameter-efficient SFT (local JSONL → adapter), writes `run_record.json` |
| `scripts/audit_jsonl.py` | Basic schema, overlap and exact-duplicate checks (no near-duplicate or benchmark-leakage audit) |
| `scripts/tokenizer_probe.py` | Compare tokenizer fragmentation on Kazakh / Russian / English |
| `scripts/compare_runs.py` | Aggregate recorded run metrics without fabricating scores |
| `configs/sft_smoke.yaml`, `configs/sft_qlora.yaml` | Small LoRA and QLoRA run settings |
| `data/examples/*.jsonl` | Tiny hand-authored toy examples, **smoke tests only** |
| `tests/test_audit.py` | Dependency-light checks |
| `results/` | Run outputs (git-ignored except `.gitkeep`) |

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
# Install a PyTorch CUDA build matching your driver/GPU, then:
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/audit_jsonl.py --train data/examples/train.jsonl --val data/examples/val.jsonl
python scripts/tokenizer_probe.py --models Qwen/Qwen3-0.6B Qwen/Qwen3-4B-Instruct-2507
python scripts/train_sft.py --config configs/sft_smoke.yaml
```

The `Makefile` targets (`test`, `audit`, `probe`, `smoke`) call `python`, so run them inside the
virtual environment.

The training command downloads model weights, requires a supported GPU, and has not been executed
against a GPU yet. Check GPU architecture, CUDA/bitsandbytes support, installed package versions and
model access before running. The 4 included training rows validate the pipeline; they are not
meaningful fine-tuning. Never report toy results as research. After a successful environment smoke
test, freeze exact package versions in `requirements.txt`.

## Data format

Human-audited train and validation JSONL files, one object per line:

```json
{"id":"example_001", "instruction":"Қазақша қысқаша түсіндіріңіз: ...", "response":"..."}
```

Point `train_file` / `val_file` in the YAML config at them. Benchmark data from KazMMLU, Belebele or
KazBench-KK must **not** be copied into the training set unless a separate, documented training
protocol excludes the evaluation split; the default is evaluation-only.

## Run record contract

Each run must save a `run_record.json` with: `run_id`, `seed`, `model_id`, `base_revision`,
`dataset_revision`, `method`, `trainable_params`, `total_params`, `train_tokens`, `walltime_s`,
`gpu_peak_allocated_gb`, `gpu_peak_reserved_gb`, `tokens_per_s`, `metrics` (actual evaluated scores),
`git_commit`, `package_versions`, `hardware`, `eval_manifest_sha256`.

**Known gaps in `train_sft.py`** (fix before the first real run): `base_revision` is unpinned, and
`train_tokens`, `tokens_per_s`, `git_commit` and `eval_manifest_sha256` are written as `null`. The
recorded `metrics` are validation scores, not held-out paper evaluation.

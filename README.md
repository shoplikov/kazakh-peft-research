<div align="center">

# kazakh-peft-research

**Experiment code for comparing parameter-efficient fine-tuning (PEFT) methods on small Qwen3 models for Kazakh.**

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/torch-2.15.0-EE4C2C?logo=pytorch&logoColor=white)
![PEFT](https://img.shields.io/badge/peft-0.22.0-FFD21E?logo=huggingface&logoColor=black)

</div>

This repository holds the code for the first paper of the master's thesis *Efficient Parameter Fine-Tuning Methods Using PEFT Frameworks for Low-Resource Kazakh Language AI Models*. It fine-tunes Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B-Instruct-2507 with LoRA, rsLoRA, DoRA and QLoRA at a matched budget. It then evaluates each run in three ways: multiple choice, Kazakh generation, and retention of Russian and English. Research notes and the paper draft are kept in a separate, private vault.

```mermaid
flowchart LR
    subgraph data ["Data"]
        D1["Training set<br/>prepare_data.py"]
        D2["Evaluation sets<br/>fetch_eval.py"]
    end
    D1 --> O["Overlap check<br/>overlap_check.py"]
    D2 --> O
    D1 --> T["Train adapter<br/>train_sft.py"]
    T --> E["Evaluate<br/>eval/run_eval.py"]
    D2 --> E
    E --> R["run_record.json"]
    R --> C["Aggregate<br/>compare_runs.py"]
    C ==> F["Figures<br/>make_figures.py"]
    Q["run_queue.py"] -.-> T
    Q -.-> E
```

Solid arrows show data flow. Dotted arrows show what `run_queue.py` drives.

## Experiments

| Phase | `make` target | Grid |
|---|---|---|
| Learning-rate pick | `lrpick` | 0.6B, seed 1, each method × {5e-5, 1e-4, 2e-4, 5e-4, 1e-3}, with one extension step if the best value is at a grid end. The rate with the lowest validation loss is frozen in `results/summary/lr_pick.json` |
| Method comparison | `m1` | 0.6B and 1.7B × 4 methods × seeds 1–3 |
| Rank sweep | `r1` | LoRA r = 4 and r = 64 (alpha = 2r) × 0.6B and 1.7B × seeds 1–3 |
| Scale check | `s1` | 4B × 4 methods × seeds 1–3 |
| Tokenizer fertility | `probe` | Tokens per word on parallel FLORES+ devtest in Kazakh, Russian and English (CPU only) |

Every run uses the same settings, defined in [`configs/p1_base.yaml`](configs/p1_base.yaml) and [`scripts/train_sft.py`](scripts/train_sft.py):
- r = 16 and alpha = 2r on all linear layers, with dropout 0.05;
- 1 epoch over 20,000 examples with effective batch 32;
- cosine schedule with 3% warmup;
- maximum length 1,024.

Micro-batch size changes only memory use. It is 8 for 0.6B and 1.7B, and 2 for 4B. Model revisions are pinned in `configs/models.yaml`.

## Quick start

All GPU work runs on an AWS g5.xlarge (A10G, 24 GB) with the Deep Learning Base OSS Nvidia Driver AMI (Ubuntu 24.04).

1. On the laptop, pin the models and prepare the data (CPU only):

   ```bash
   python3 -I scripts/pin_models.py
   python3 -I scripts/prepare_data.py
   python3 -I scripts/fetch_eval.py
   python3 -I scripts/overlap_check.py
   ```

2. Copy the code and data to the instance, then build the environment there from `requirements.lock`:

   ```bash
   scripts/aws/push.sh <ssh-host>
   ssh <ssh-host> 'bash kazakh-peft-research/scripts/aws/setup.sh'
   ```

3. On the instance, run a phase. `SHARD=i/n` splits one phase across n instances:

   ```bash
   make lrpick SHARD=0/2      # on instance 1
   make lrpick SHARD=1/2      # on instance 2
   make lrpick                # after both shards finish, on one host that has all results; freezes the rates
   make m1 && make r1 && make s1
   ```

4. Copy the results back to the laptop, aggregate them and draw the figures:

   ```bash
   scripts/aws/pull.sh <ssh-host>
   make summary
   .venv/bin/python -I scripts/figures/make_figures.py --out <dir>
   ```

> [!IMPORTANT]
> FLORES+ is gated. Its text stays in `data/eval/` and `results/`, which are both git-ignored. It must never be committed or published. Belebele, KazMMLU, FLORES+ and the language-confusion benchmark are used for evaluation only, never for training.

## Outputs

Each run writes `results/<run_id>/run_record.json`. The record holds:
- the run ID, seed, model ID and pinned revisions;
- the method and the trainable and total parameter counts;
- wall time and peak GPU memory;
- the evaluated `metrics`;
- package versions, hardware and the SHA-256 of the evaluation manifest;
- `git_commit`. When the tree has uncommitted changes, it has the form `<sha>-dirty+code:<fingerprint>`, where the fingerprint is a hash of `scripts/`, `configs/` and `requirements.lock`.

Per-item predictions are saved in `results/<run_id>/predictions/`. `make summary` writes `results/summary/{runs,deltas,variants}.csv`. Each change against the untuned model comes with a paired bootstrap 95% CI (1,000 resamples).

A phase skips any run whose `run_record.json` already exists, so you can restart a phase safely.

## Project structure

```text
configs/
  p1_base.yaml          # fixed settings for every run
  p1_{lora,rslora,dora,qlora}.yaml
  lr_grid.yaml          # learning-rate grid
  models.yaml           # pinned model revisions
scripts/
  common.py             # paths, chat format, hashing, provenance
  prepare_data.py       # dedup and train/val/test split of the training set
  fetch_eval.py         # evaluation sets at pinned revisions + manifest
  overlap_check.py      # 13-gram train/eval overlap (counts only)
  pin_models.py         # resolve model revisions
  train_sft.py          # one PEFT run -> adapter + run_record.json
  run_queue.py          # phases lrpick / m1 / r1 / s1, sharding
  eval/                 # multiple-choice, generation and metric code
  compare_runs.py       # aggregate run records
  tokenizer_probe.py    # tokenizer fertility analysis
  figures/make_figures.py
  aws/                  # push.sh, pull.sh, setup.sh
tests/                  # CPU-only unit tests
```

## Testing

```bash
make test
```

The tests run on the CPU and need no model downloads.

<details>
<summary>Legacy starter files</summary>

`configs/sft_smoke.yaml`, `configs/sft_qlora.yaml`, `scripts/audit_jsonl.py` and `data/examples/*.jsonl` come from the original scaffold (`make audit`). The toy examples only check that the pipeline runs. They are never reported as results.

</details>

## License

The code is released under the MIT License (see `LICENSE`). The datasets used for evaluation keep their own licenses and terms and are not included in this repository.

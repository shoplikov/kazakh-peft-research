#!/usr/bin/env python3
"""Paper 1 trainer: LoRA / rsLoRA / DoRA / QLoRA instruction tuning at a matched budget.

Implements `4 Experiments/P1-M1 Method comparison.md` -> "Setup (fixed for every run)":
- Qwen3 chat template, thinking off, no system prompt, loss on the assistant answer only
  (answer tokens + the closing <|im_end|>); the prompt is built exactly as at generation time.
- 1 epoch over the fixed 20k subset, effective batch 32, cosine schedule, 3% warmup,
  AdamW (torch) betas (0.9, 0.999), eps 1e-8, weight decay 0, grad clip 1.0, no packing,
  right truncation at max_length; non-padding training tokens are counted.
- Adapter r=16, alpha=32, dropout 0.05, all-linear, no bias. rsLoRA: use_rslora. DoRA: use_dora.
  QLoRA: LoRA on an NF4 base with double quantization and bf16 compute.
- Validation loss at the end of the epoch (learning-rate pick only; never a paper result).

A plain `transformers.Trainer` with an explicit collator is used instead of TRL's SFTTrainer so that
tokenization, masking and truncation are identical across variants and visible in this file.

Usage:
  python scripts/train_sft.py --config configs/p1_lora.yaml --model 0.6b --lr 2e-4 --seed 1
"""
from __future__ import annotations

import argparse
import re
import os
import json
import math
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (PROCESSED, RESULTS, ROOT, chat_prompt, eval_manifest_sha256, git_commit,  # noqa: E402
                    hardware, load_models, package_versions, read_jsonl, sha256_file, user_turn, write_json)

METHODS = ('lora', 'rslora', 'dora', 'qlora')


def load_config(args) -> dict:
    import yaml
    cfg = yaml.safe_load((ROOT / 'configs' / 'p1_base.yaml').read_text(encoding='utf-8'))
    cfg.update(yaml.safe_load(Path(args.config).read_text(encoding='utf-8')) or {})
    for key in ('model', 'lr', 'seed', 'rank', 'alpha', 'max_steps', 'train_limit', 'micro_batch', 'tag', 'data'):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    if cfg['method'] not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    if cfg.get('alpha') is None:
        cfg['alpha'] = 2 * cfg['rank']
    micro = cfg['micro_batch'] if isinstance(cfg['micro_batch'], int) else cfg['micro_batch'][cfg['model']]
    if cfg['effective_batch'] % micro:
        raise ValueError('effective_batch must be a multiple of micro_batch')
    cfg['micro_batch'] = micro
    cfg['grad_accum'] = cfg['effective_batch'] // micro
    return cfg


def train_file(cfg: dict) -> Path:
    if not cfg.get('data'):
        return PROCESSED / 'train.jsonl'
    if not re.fullmatch(r'[a-z0-9]+(?:[a-z0-9_]*[a-z0-9])?', cfg['data']):
        raise ValueError('--data must be lowercase letters, digits and underscores')
    return ROOT / 'data' / 'p2' / cfg['data'] / 'train.jsonl'


def dataset_manifest(cfg: dict) -> Path:
    return train_file(cfg).parent / 'manifest.json' if cfg.get('data') else ROOT / 'data' / 'manifest.json'


def lr_tag(lr: float) -> str:
    """2e-4 -> '2e-4', 2.5e-5 -> '2.5e-5' (no rounding, so grid extensions never collide)."""
    mantissa, exponent = f'{lr:e}'.split('e')
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def run_name(cfg: dict) -> str:
    lr = lr_tag(cfg['lr'])
    if cfg.get('data'):  # Paper 2: training set under data/p2/<name>/
        name = f"p2-{cfg['model']}-{cfg['data']}-{cfg['method']}-r{cfg['rank']}-lr{lr}-s{cfg['seed']}"
        return name + (f"-{cfg['tag']}" if cfg.get('tag') else '')
    name = f"p1-{cfg['model']}-{cfg['method']}-r{cfg['rank']}-lr{lr}-s{cfg['seed']}"
    return name + (f"-{cfg['tag']}" if cfg.get('tag') else '')


def tokenize(rows: list[dict], tokenizer, max_length: int) -> tuple[list[dict], dict]:
    """prompt = chat template with generation prompt; completion = answer + <|im_end|>."""
    out, truncated, no_loss = [], 0, 0
    eos = tokenizer.eos_token
    for row in rows:
        prompt_ids = tokenizer(chat_prompt(tokenizer, user_turn(row)), add_special_tokens=False)['input_ids']
        completion_ids = tokenizer(row['output'].strip() + eos, add_special_tokens=False)['input_ids']
        ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids
        if len(ids) > max_length:
            truncated += 1
            ids, labels = ids[:max_length], labels[:max_length]
        if all(label == -100 for label in labels):
            no_loss += 1
        out.append({'input_ids': ids, 'labels': labels})
    stats = {'examples': len(rows), 'truncated': truncated, 'truncated_share': truncated / max(1, len(rows)),
             'examples_without_loss_tokens': no_loss,
             'non_padding_tokens': sum(len(r['input_ids']) for r in out),
             'loss_tokens': sum(sum(1 for label in r['labels'] if label != -100) for r in out)}
    return out, stats


class Collator:
    """Right-pad to the longest sequence in the batch; padding never carries loss."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        import torch
        width = max(len(b['input_ids']) for b in batch)
        ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b['input_ids'])
            ids[i, :n] = torch.tensor(b['input_ids'])
            labels[i, :n] = torch.tensor(b['labels'])
            mask[i, :n] = 1
        return {'input_ids': ids, 'labels': labels, 'attention_mask': mask}


def load_base(model_id: str, revision: str, method: str, gradient_checkpointing: bool):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kwargs = {'revision': revision, 'dtype': torch.bfloat16, 'device_map': {'': 0},
              'attn_implementation': 'sdpa'}
    if method == 'qlora':
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.config.use_cache = False
    if method == 'qlora':
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs={'use_reentrant': False})
    elif gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description='Paper 1 PEFT trainer')
    parser.add_argument('--config', type=Path, required=True, help='configs/p1_<method>.yaml')
    parser.add_argument('--model', choices=['0.6b', '1.7b', '4b'])
    parser.add_argument('--lr', type=float)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--rank', type=int)
    parser.add_argument('--alpha', type=int)
    parser.add_argument('--micro-batch', dest='micro_batch', type=int)
    parser.add_argument('--max-steps', dest='max_steps', type=int, help='smoke tests only')
    parser.add_argument('--train-limit', dest='train_limit', type=int, help='smoke tests only')
    parser.add_argument('--tag', help='suffix for the run id (e.g. smoke)')
    parser.add_argument('--data', help='Paper 2: train on data/p2/<name>/train.jsonl (validation split unchanged)')
    parser.add_argument('--out-root', type=Path, default=RESULTS)
    args = parser.parse_args()
    cfg = load_config(args)
    run_id = run_name(cfg)
    out_dir = args.out_root / run_id
    if (out_dir / 'run_record.json').exists():
        print(f'{run_id}: already done, skipping')
        return

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    pins = load_models()[cfg['model']]
    model_id, revision = pins['model_id'], pins['revision']
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    assert tokenizer.pad_token_id is not None and tokenizer.eos_token == '<|im_end|>'

    train_path, val_path = train_file(cfg), PROCESSED / 'val.jsonl'
    train_rows, val_rows = read_jsonl(train_path), read_jsonl(val_path)
    smoke = bool(cfg.get('train_limit') or cfg.get('max_steps'))
    if cfg.get('train_limit'):
        train_rows, val_rows = train_rows[:cfg['train_limit']], val_rows[:max(8, cfg['train_limit'] // 4)]
    train_ds, train_stats = tokenize(train_rows, tokenizer, cfg['max_length'])
    val_ds, val_stats = tokenize(val_rows, tokenizer, cfg['max_length'])
    print('train tokens:', train_stats)
    if not smoke and train_stats['truncated_share'] > 0.01:
        raise RuntimeError(f"{train_stats['truncated_share']:.2%} of training examples exceed "
                           f"{cfg['max_length']} tokens: the protocol says raise max_length to 2048 for all variants")

    set_seed(cfg['seed'])  # adapter initialization
    model = load_base(model_id, revision, cfg['method'], cfg['gradient_checkpointing'])
    lora = LoraConfig(task_type='CAUSAL_LM', r=cfg['rank'], lora_alpha=cfg['alpha'],
                      lora_dropout=cfg['dropout'], target_modules='all-linear', bias='none',
                      use_rslora=cfg['method'] == 'rslora', use_dora=cfg['method'] == 'dora')
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    steps_per_epoch = math.ceil(len(train_ds) / cfg['effective_batch'])
    total_steps = cfg.get('max_steps') or steps_per_epoch
    warmup = math.ceil(cfg['warmup_ratio'] * total_steps)
    targs = TrainingArguments(
        output_dir=str(out_dir / 'trainer'), seed=cfg['seed'], data_seed=cfg['seed'],
        per_device_train_batch_size=cfg['micro_batch'], per_device_eval_batch_size=cfg['micro_batch'],
        gradient_accumulation_steps=cfg['grad_accum'], num_train_epochs=1,
        max_steps=cfg.get('max_steps') or -1, learning_rate=cfg['lr'], lr_scheduler_type='cosine',
        warmup_steps=warmup, optim='adamw_torch', adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8,
        weight_decay=0.0, max_grad_norm=1.0, bf16=True, logging_steps=10, save_strategy='no',
        eval_strategy='no', report_to='none', remove_unused_columns=False, dataloader_num_workers=2)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=Collator(tokenizer.pad_token_id))

    for i, batch in enumerate(trainer.get_train_dataloader()):  # loss-mask check on sample batches
        if int((batch['labels'] != -100).sum()) == 0:
            raise RuntimeError(f'empty assistant loss mask in sample batch {i}')
        if i >= 4:
            break

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    train_out = trainer.train()
    train_time = time.perf_counter() - start
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30
    val_metrics = trainer.evaluate()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir / 'adapter'))
    adapter_mb = sum(p.stat().st_size for p in (out_dir / 'adapter').rglob('*') if p.is_file()) / 2**20
    tokens = None if cfg.get('max_steps') else train_stats['non_padding_tokens']

    record = {
        'run_id': run_id, 'seed': cfg['seed'], 'model_id': model_id, 'model_key': cfg['model'],
        'base_revision': revision,
        'dataset_revision': json.loads(dataset_manifest(cfg).read_text(encoding='utf-8')),
        'train_data': cfg.get('data') or 'p1-translated',
        'method': cfg['method'], 'rank': cfg['rank'], 'alpha': cfg['alpha'], 'lr': cfg['lr'],
        'trainable_params': trainable, 'total_params': total,
        'train_tokens': tokens, 'train_loss_tokens': train_stats['loss_tokens'] if tokens else None,
        'train_truncation': train_stats, 'walltime_s': round(train_time, 1),
        'gpu_hours': round(train_time / 3600, 4),
        'gpu_peak_allocated_gb': round(peak_alloc, 3), 'gpu_peak_reserved_gb': round(peak_res, 3),
        'tokens_per_s': round(tokens / train_time, 1) if tokens else None,
        'adapter_mb': round(adapter_mb, 2), 'optimizer_steps': train_out.global_step,
        'train_loss': train_out.training_loss,
        'validation': {'loss': val_metrics.get('eval_loss'), 'examples': val_stats['examples'],
                       'scope': 'validation split; learning-rate pick only'},
        'metrics': {},  # filled by scripts/eval/run_eval.py with held-out evaluation scores
        'config': cfg, 'smoke': smoke, 'git_commit': git_commit(), 'package_versions': package_versions(),
        'hardware': hardware(), 'eval_manifest_sha256': eval_manifest_sha256(),
        'train_file_sha256': sha256_file(train_path), 'status': 'trained',
    }
    write_json(out_dir / 'run_record.json', record)
    shutil.rmtree(out_dir / 'trainer', ignore_errors=True)
    print(json.dumps({k: record[k] for k in ('run_id', 'trainable_params', 'walltime_s', 'validation',
                                             'gpu_peak_allocated_gb', 'tokens_per_s')}, indent=1))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Version-sensitive starter LoRA/QLoRA training with TRL/PEFT.

Requires installed ML deps + a real supported CUDA GPU; not executed on GPU by
this project-pack author. Training tiny examples is a *smoke test only*.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description='Kazakh PEFT baseline trainer')
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    import yaml
    import torch
    import transformers
    import peft
    import trl
    import datasets
    from datasets import Dataset, load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    root = Path(__file__).resolve().parents[1]

    def resolve(file_name: str) -> Path:
        path = Path(file_name)
        return path if path.is_absolute() else root / path

    train_path, val_path = resolve(config['train_file']), resolve(config['val_file'])
    output_dir = resolve(config['output_dir'])
    # Audits before any weight downloads.
    from audit_jsonl import audit, load_records
    tr_rows, va_rows = load_records(train_path), load_records(val_path)
    audit_result = audit(tr_rows, va_rows)
    if any(audit_result[k] > 0 for k in ('duplicate_pairs_in_train',
            'duplicate_pairs_in_val', 'shared_train_val_pairs', 'shared_train_val_instructions')):
        raise ValueError(f'Exact overlap found: {audit_result}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for this starter. Check PyTorch build and GPU availability.')
    seed = int(config.get('seed', 42))
    set_seed(seed)
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    gpu_name = torch.cuda.get_device_name(local_rank)
    gpu_total_gb = torch.cuda.get_device_properties(local_rank).total_memory / 2**30
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_id = config['model_id']
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if not tokenizer.chat_template:
        raise ValueError('Chosen tokenizer has no verified chat template: use an instruct/chat checkpoint.')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantized = bool(config.get('quantize_4bit', False))
    quant_cfg = None
    if quantized:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    model_kwargs = {'dtype': dtype, 'device_map': {'': local_rank}}
    if quant_cfg is not None:
        model_kwargs['quantization_config'] = quant_cfg
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.config.use_cache = False
    if quantized:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=bool(config.get('gradient_checkpointing', True))
        )

    lora_config = LoraConfig(
        task_type='CAUSAL_LM',
        r=int(config['rank']),
        lora_alpha=int(config['alpha']),
        lora_dropout=float(config.get('dropout', 0.05)),
        target_modules=config.get('target_modules', 'all-linear'),
        bias='none',
        use_rslora=bool(config.get('use_rslora', False)),
        use_dora=bool(config.get('use_dora', False)),
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    print(f'Trainable: {trainable:,} / {total:,} ({trainable/total:.3%})')

    def as_messages(rows: list[dict]) -> Dataset:
        return Dataset.from_list([{
            'messages': [
                {'role': 'user', 'content': row['instruction']},
                {'role': 'assistant', 'content': row['response']},
            ]
        } for row in rows])

    steps = int(config.get('max_steps', -1))
    training_args = SFTConfig(
        output_dir=str(output_dir),
        seed=seed,
        data_seed=seed,
        max_length=int(config.get('max_length', 1024)),
        assistant_only_loss=True,  # Qwen3 template support per TRL docs; check mask at runtime.
        per_device_train_batch_size=int(config.get('per_device_train_batch_size', 1)),
        per_device_eval_batch_size=int(config.get('per_device_eval_batch_size', 1)),
        gradient_accumulation_steps=int(config.get('gradient_accumulation_steps', 4)),
        num_train_epochs=float(config.get('num_train_epochs', 1)),
        max_steps=steps,
        learning_rate=float(config.get('learning_rate', 1e-4)),
        logging_steps=int(config.get('logging_steps', 10)),
        save_steps=int(config.get('save_steps', 200)),
        eval_strategy='epoch',
        save_strategy='no',
        report_to='none',
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=bool(config.get('gradient_checkpointing', True)),
        packing=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=as_messages(tr_rows),
        eval_dataset=as_messages(va_rows),
        processing_class=tokenizer,
    )
    torch.cuda.reset_peak_memory_stats(local_rank)
    start = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - start
    eval_results = trainer.evaluate()  # validation only; NOT a test benchmark result.
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir / 'adapter'))
    tokenizer.save_pretrained(str(output_dir / 'adapter'))

    record = {
        'run_id': output_dir.name, 'seed': seed, 'model_id': model_id,
        'base_revision': 'UNPINNED; pin model commit for publication',
        'dataset_revision': {'train_sha256': sha256(train_path), 'val_sha256': sha256(val_path)},
        'method': config.get('method', 'lora'), 'quantize_4bit': quantized,
        'trainable_params': trainable, 'total_params': total,
        'train_tokens': None,  # must instrument actual non-padding optimization tokens
        'walltime_s': round(elapsed, 2),
        'gpu_peak_allocated_gb': round(torch.cuda.max_memory_allocated(local_rank) / 2**30, 3),
        'gpu_peak_reserved_gb': round(torch.cuda.max_memory_reserved(local_rank) / 2**30, 3),
        'tokens_per_s': None,  # requires accurate token accounting
        'metrics': {k: float(v) for k, v in eval_results.items() if isinstance(v, (int, float))},
        'metrics_scope': 'validation (training-associated), NOT held-out paper evaluation',
        'git_commit': None,
        'package_versions': {'torch': torch.__version__, 'transformers': transformers.__version__,
                             'peft': peft.__version__, 'trl': trl.__version__, 'datasets': datasets.__version__},
        'hardware': {'gpu_name': gpu_name, 'gpu_total_gb': round(gpu_total_gb, 1),
                     'visible_gpu_count': torch.cuda.device_count(), 'python': platform.python_version()},
        'eval_manifest_sha256': None, 'source_config': str(args.config),
        'audit': audit_result,
        'warning': 'Use non-toy licensed data, pin revisions, audit assistant loss masks, and run independent evaluation before research claims.',
    }
    (output_dir / 'run_record.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

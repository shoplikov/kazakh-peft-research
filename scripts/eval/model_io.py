"""Load a model for evaluation: an untuned base (bf16 or 4-bit) or a trained run (base + adapter).

Every PEFT variant is evaluated the way it was trained: LoRA, rsLoRA and DoRA on the bf16 base,
QLoRA on its 4-bit NF4 base (Evaluation Protocol -> "QLoRA arm"). Adapters are not merged, so the
4-bit arm is not re-quantized after merging.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, load_models  # noqa: E402


def _quant_config():
    import torch
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16)


def load_base(model_id: str, revision: str, quant4: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kwargs = {'revision': revision, 'dtype': torch.bfloat16, 'device_map': {'': 0},
              'attn_implementation': 'sdpa'}
    if quant4:
        kwargs['quantization_config'] = _quant_config()
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    return model, tokenizer


def load_for_eval(run: str | None = None, model_key: str | None = None, quant4: bool = False,
                  results_root: Path = RESULTS):
    """Return (model, tokenizer, info). Give either a trained `run` id or an untuned `model_key`."""
    if run:
        run_dir = Path(results_root) / run
        record = json.loads((run_dir / 'run_record.json').read_text(encoding='utf-8'))
        quant4 = record['method'] == 'qlora'
        model, tokenizer = load_base(record['model_id'], record['base_revision'], quant4)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(run_dir / 'adapter'))
        info = {'model_key': record.get('model_key'), 'model_id': record['model_id'],
                'base_revision': record['base_revision'], 'method': record['method'], 'quant4': quant4}
    else:
        spec = load_models()[model_key]
        model, tokenizer = load_base(spec['model_id'], spec['revision'], quant4)
        info = {'model_key': model_key, 'model_id': spec['model_id'], 'base_revision': spec['revision'],
                'method': 'untuned-4bit' if quant4 else 'untuned', 'quant4': quant4}
    model.eval()
    model.config.use_cache = True
    return model, tokenizer, info

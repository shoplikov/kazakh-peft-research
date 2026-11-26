"""Shared helpers for the Paper 1 pipeline: paths, normalization, hashing, chat formatting, provenance.

The vault (~/Notes/Thesis) is the spec. Settings quoted here come from
`4 Experiments/P1-M1 Method comparison.md` -> "Setup (fixed for every run)" and
`3 Methods and Data/Evaluation Protocol.md` -> "Paper 1 evaluation suite".
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
PROCESSED = DATA / 'processed'
EVAL = DATA / 'eval'
RESULTS = ROOT / 'results'
CACHE = ROOT / '.cache'

# Pinned revisions (resolved from the Hugging Face API on 2026-11-26).
TRAIN_DATASET = 'AmanMussa/kazakh-instruction-v2'
TRAIN_DATASET_REVISION = 'c641407ee50723c84a43ea2ec867b464d3893c12'
TRAIN_FILE = 'kaz_instructions.json'
SPLIT_SEED = 20261031
N_VAL, N_TEST, N_TRAIN = 500, 500, 20_000

# Model revisions are pinned in configs/models.yaml (written by scripts/pin_models.py).
MODELS_FILE = ROOT / 'configs' / 'models.yaml'

KAZAKH_LETTERS = set('әғқңөұүһіӘҒҚҢӨҰҮҺІ')


def normalize_text(text: str) -> str:
    """Unicode NFC, collapse whitespace, case fold (dedup key only; never used for training text)."""
    text = unicodedata.normalize('NFC', text or '')
    text = re.sub(r'\s+', ' ', text).strip()
    return text.casefold()


def instruction_hash(instruction: str) -> str:
    return hashlib.sha256(normalize_text(instruction).encode('utf-8')).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def user_turn(row: dict) -> str:
    """Field mapping: instruction, plus a blank line and input when input is not empty."""
    instruction = (row.get('instruction') or '').strip()
    extra = (row.get('input') or '').strip()
    return f'{instruction}\n\n{extra}' if extra else instruction


def to_messages(row: dict) -> list[dict]:
    """No system prompt; assistant turn is the dataset output."""
    return [
        {'role': 'user', 'content': user_turn(row)},
        {'role': 'assistant', 'content': (row.get('output') or '').strip()},
    ]


def chat_prompt(tokenizer, user_text: str) -> str:
    """Generation prompt through the chat template, thinking disabled, no system prompt."""
    return tokenizer.apply_chat_template(
        [{'role': 'user', 'content': user_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def git_commit() -> str | None:
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit + (f'-dirty+code:{code_fingerprint()}' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return None


def code_fingerprint() -> str:
    """SHA-256 (first 16 hex) over the experiment code and settings: scripts/**/*.py, configs/*.yaml and
    requirements.lock, by relative path and content. Lets a run made from an uncommitted tree be matched
    to the commit that later records the same files."""
    h = hashlib.sha256()
    files = sorted([*ROOT.glob('scripts/**/*.py'), *ROOT.glob('configs/*.yaml'), ROOT / 'requirements.lock'])
    for path in files:
        if path.is_file() and '__pycache__' not in path.parts:
            h.update(str(path.relative_to(ROOT)).encode() + b'\0' + path.read_bytes() + b'\0')
    return h.hexdigest()[:16]


def package_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {'python': platform.python_version()}
    for name in ('torch', 'transformers', 'peft', 'trl', 'datasets', 'accelerate', 'bitsandbytes',
                 'lm_eval', 'sacrebleu', 'fasttext-numpy2-wheel', 'hfst', 'datasketch', 'numpy'):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def hardware() -> dict:
    info = {'platform': platform.platform(), 'cpu': platform.processor() or platform.machine()}
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(gpu_name=props.name, gpu_total_gb=round(props.total_memory / 2**30, 1),
                        gpu_count=torch.cuda.device_count(), cuda=torch.version.cuda)
    except ImportError:
        pass
    try:
        import urllib.request
        req = urllib.request.Request('http://169.254.169.254/latest/meta-data/instance-type')
        token_req = urllib.request.Request('http://169.254.169.254/latest/api/token', method='PUT',
                                           headers={'X-aws-ec2-metadata-token-ttl-seconds': '60'})
        token = urllib.request.urlopen(token_req, timeout=0.5).read().decode()
        req.add_header('X-aws-ec2-metadata-token', token)
        info['aws_instance_type'] = urllib.request.urlopen(req, timeout=0.5).read().decode()
    except Exception:  # not on EC2
        pass
    return info


def load_models() -> dict:
    import yaml
    if not MODELS_FILE.exists():
        raise FileNotFoundError(f'{MODELS_FILE} missing: run scripts/pin_models.py first')
    return yaml.safe_load(MODELS_FILE.read_text(encoding='utf-8'))


def eval_manifest_sha256() -> str | None:
    path = EVAL / 'manifest.json'
    return sha256_file(path) if path.exists() else None

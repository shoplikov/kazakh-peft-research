#!/usr/bin/env bash
# Run ON the instance (Deep Learning Base OSS Nvidia Driver AMI, Ubuntu 24.04) after scripts/aws/push.sh.
# Builds .venv with the exact versions in requirements.lock; torch from the CUDA 13.2 wheel index.
set -euo pipefail
cd ~/kazakh-peft-research
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu132 -r requirements.lock
.venv/bin/python -I -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

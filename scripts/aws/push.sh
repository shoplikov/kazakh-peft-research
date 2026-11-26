#!/usr/bin/env bash
# Laptop -> instance: code, prepared data, evaluation sets and tool files. Usage: push.sh <ssh-host>
# The instance is private to this project; FLORES+ files never go anywhere public.
set -euo pipefail
HOST=${1:?ssh host}
cd "$(dirname "$0")/../.."
rsync -az --delete --exclude .venv --exclude results --exclude logs --exclude __pycache__ \
  ./ "$HOST:kazakh-peft-research/"

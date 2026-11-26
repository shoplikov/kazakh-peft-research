#!/usr/bin/env bash
# Instance -> laptop: run records, predictions and adapters under results/. Usage: pull.sh <ssh-host>
set -euo pipefail
HOST=${1:?ssh host}
cd "$(dirname "$0")/../.."
rsync -az "$HOST:kazakh-peft-research/results/" results/

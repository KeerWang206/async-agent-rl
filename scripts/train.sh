#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/gpu.sh
test -s models/Qwen2.5-1.5B-Instruct/REVISION
nvidia-smi --query-gpu=name,memory.free --format=csv
exec python -u -m webshop_rl.train "$@"

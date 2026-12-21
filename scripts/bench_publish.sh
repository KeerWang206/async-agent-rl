#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export DEVICE=${DEVICE:-0}
[[ "$DEVICE" =~ ^[0-9]+$ ]]
nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1 < 41000 {exit 1} END {if(NR!=1)exit 1}'
source scripts/gpu.sh
exec python -u -m webshop_rl.bench_publish "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export DEVICE=0,1
source scripts/gpu.sh
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1<42000 {exit 1} END {if(NR!=2)exit 1}'
if test -f "$3/job.txt"; then
    test "$(cat "$3/job.txt")" = fsdp
else
    mkdir "$3"
fi
exec torchrun --standalone --nproc-per-node 2 -m webshop_rl.sharded "$@"

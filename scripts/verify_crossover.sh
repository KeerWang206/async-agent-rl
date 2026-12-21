#!/usr/bin/env bash
# CPU-only, independent environment replay and matched-step verification.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=""
root=$1
sha256sum -c reports/extension.sha256
sha256sum -c reports/data.sha256
python -m webshop_rl.analyze_crossover "$root"
for side in 0 1; do
    python -m webshop_rl.replay "$root/$side"/train_???.jsonl
done

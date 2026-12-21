#!/bin/bash
# From this checkout, verify a complete run without touching GPU state.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=""
dir=$1
sha256sum -c reports/data.sha256
python -m pytest -q
python -m webshop_rl.diagnose "$dir"
if test -f "$dir/latest.pt"; then
    python -m webshop_rl.verify_state "$dir"
fi
for snap in "$dir"/actor_???; do
    step=${snap##*_}
    python -m webshop_rl.verify_checkpoint "$snap"
    python -m webshop_rl.compare "$dir/dev_000.jsonl" "$dir/dev_$step.jsonl" --split dev --out "$dir/dev_${step}_vs_base.json"
done
python -m webshop_rl.replay "$dir"/dev_???.jsonl "$dir"/train_???.jsonl

#!/usr/bin/env bash
# Run two independent processes on separate L40S GPUs only after the pilot finishes.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
dest=$1
step=$2
out="$dest/test_$step"
test -d "$dest/actor_$step"
test ! -e "$out"
mkdir "$out"
python -m webshop_rl.compare "$dest/dev_000.jsonl" "$dest/dev_$step.jsonl" --split dev --out "$out/dev_comparison.json"
python - "$out/dev_comparison.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
if min(d['paired'][key]['change'] for key in ('won','score'))<=0:
    raise SystemExit("Development result inconclusive, skipping holdout")
PY
run_eval() {
    export DEVICE=$1
    source scripts/gpu.sh
    python -u -m webshop_rl.rollout --split test --model "$2" --out "$out/$3" >"$out/$3.log" 2>&1
}
run_eval 0 models/Qwen2.5-1.5B-Instruct before &
before=$!
run_eval 1 "$dest/actor_$step" after &
after=$!
rc=0
wait "$before" || rc=1
wait "$after" || rc=1
if test "$rc" != 0; then
    tail -n 8 "$out"/*.log
    exit 1
fi
python -m webshop_rl.compare "$out/before.jsonl" "$out/after.jsonl" --split test --out "$out/comparison.json"

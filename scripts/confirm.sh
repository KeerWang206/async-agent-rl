#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
root=$1
test ! -e "$root/confirm"
sha256sum -c reports/extension.sha256
cmp data/extension.json "$root/plan.json"
python -m webshop_rl.audit_targets "$root"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1 < 41000 {exit 1} END {if(NR!=2)exit 1}'
mkdir "$root/confirm"
eval_side() {
  export DEVICE="$1"
  source scripts/gpu.sh
  exec python -u -m webshop_rl.eval_extension "$root" "$2" >"$root/confirm/$2.log" 2>&1
}
eval_side 0 keep &
a=$!
eval_side 1 remove &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if test "$rc" != 0; then
    tail -n 9 "$root"/confirm/*.log
    exit 1
fi
python -m webshop_rl.analyze_extension "$root"

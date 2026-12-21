#!/usr/bin/env bash
# Both jobs use independent models and processes. No cross-arm updates.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
root=${1:-runs/continuation}
test ! -e "$root"
test -s runs/pilot_v5/latest.pt
test -f data/extension.json
sha256sum -c reports/extension.sha256
nvidia-smi --query-gpu=index,memory.free --format=csv
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1 < 44000 {exit 1} END {if(NR!=2)exit 1}'
mkdir "$root"
cp data/extension.json "$root/plan.json"
launch_arm() {
  local arm=$1 card=$2
  export DEVICE="$card"
  exec bash scripts/train.sh --colocate --resume runs/pilot_v5 --arm "$arm" --steps 24 --every 6 --groups 4 --size 4 --budget 3072 --out "$root/$arm" >"$root/$arm.log" 2>&1
}
launch_arm keep 0 &
a=$!
launch_arm remove 1 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
for arm in keep remove; do
  tail -n 4 "$root/$arm.log" | cut -c1-175
  test -s "$root/$arm/dev_024.json" || rc=1
done
exit "$rc"

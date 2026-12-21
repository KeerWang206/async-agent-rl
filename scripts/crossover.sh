#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
root=$1
axis=$2
steps=$3
if test -e "$root"; then
    test "$axis" = stack
    test "$(cat "$root/job.txt")" = stack
else
    mkdir "$root"
fi
sha256sum -c reports/extension.sha256
test -s runs/pilot_v5/latest.pt
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1 < 44000 {exit 1} END {if(NR!=2)exit 1}'
launch_side() {
    export DEVICE=$1
    source scripts/gpu.sh
    exec python -u -m webshop_rl.crossover "$root" "$1" "$axis" "$steps" >>"$root/$1.log" 2>&1
}
launch_side 0 &
a=$!
launch_side 1 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if test "$rc" != 0; then
    tail -n 10 "$root"/*.log
    exit 1
fi

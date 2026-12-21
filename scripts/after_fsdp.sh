#!/usr/bin/env bash
# Start the online comparison only after a successful distributed replay.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
prior=$1
out=$2
mkdir -p "$out"
echo "Waiting for $prior"
while ! test -e "$prior/DONE"; do
    if test -e "$out/PAUSE" || test -e "$prior/PAUSE"; then exit 0; fi
    sleep 10
done
test -s "$prior/summary.json"
if test -e "$out/PAUSE" || test -e "$prior/PAUSE"; then exit 0; fi
python -u -m webshop_rl.shared_run stack "$out"
if test -f "$out/DONE"; then
    bash scripts/verify_stack.sh "$out" >"$out/verification.log" 2>&1
    touch "$out/VERIFIED"
    echo "Online comparison and independent replay complete"
fi

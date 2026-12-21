#!/usr/bin/env bash
# Recheck the continuation from saved actions. No new policy samples or GPU jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=""
root=${1:-runs/paired24}
sha256sum -c reports/data.sha256
sha256sum -c reports/extension.sha256
cmp data/extension.json "$root/plan.json"
python -m pytest -q
python -m webshop_rl.audit_targets "$root"
python -m webshop_rl.credit_audit "$root"
python -m webshop_rl.profile_extension "$root"
for arm in keep remove; do
    python -m webshop_rl.verify_state "$root/$arm"
    test -s "$root/$arm/state_024_verification.json"
    python -m webshop_rl.replay "$root/$arm"/train_{013..024}.jsonl "$root/$arm"/dev_{018,024}.jsonl
done
python -m webshop_rl.replay "$root"/confirm/{base,step12,keep,remove}.jsonl
python -m webshop_rl.analyze_extension "$root"
python -m webshop_rl.shop_outcomes "$root"

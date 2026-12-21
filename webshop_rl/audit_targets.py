"""Check actual goal identities for each branch and audit the frozen evaluation set."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .env import Shop
from .extension import fingerprint, key, read_plan


def audit(shop, root):
    plan = read_plan(shop)
    if plan != json.loads((root / "plan.json").read_text()):
        raise ValueError("target list changed")
    labels = json.loads(Path("data/items_ins_v2_1000.json").read_text())
    ids = plan["goals"]
    held = [shop.goals[i] for i in ids]
    reserved_text = {key(g["asin"], labels) for g in held}
    known = {key(a, labels) for a in shop.split["dev"] + shop.split["test"]}
    schedules = {
        k: [shop.goals[i] for i in group] for k, group in plan["training"].items()
    }
    scheduled_asins = {g["asin"] for group in schedules.values() for g in group}
    scheduled_text = {key(a, labels) for a in scheduled_asins}
    historic = set()
    for path in Path("runs").glob("pilot*/train_???.jsonl"):
        historic.update(
            json.loads(line)["asin"] for line in path.read_text().splitlines()
        )
    historic_text = {key(a, labels) for a in historic}
    overlap = reserved_text & (known | scheduled_text | historic_text)
    if (
        overlap
        or len(reserved_text) != len(ids)
        or len({g["asin"] for g in held}) != len(ids)
    ):
        raise ValueError("reserved task overlap")
    bad = set(json.loads(Path("reports/options.json").read_text())["train"]["ids"])
    return {
        "plan": fingerprint(),
        "reserved": len(held),
        "unique_instructions": len(reserved_text),
        "instruction_overlap": len(overlap),
        "historical_target_asins": len(historic),
        "planned_target_asins": len(scheduled_asins),
        "blocked_asins": len(plan["blocked_asins"]),
        "required_option_counts": dict(Counter(len(g["options"]) for g in held)),
        "goal_ids_undercredited": sorted(bad.intersection(ids)),
        "new_training_groups_undercredited": [
            i for k, v in plan["training"].items() if int(k) > 12 for i in v if i in bad
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    dest = p.parse_args().root
    with Shop() as shop:
        shop.check()
        report = audit(shop, dest)
    (dest / "targets.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)

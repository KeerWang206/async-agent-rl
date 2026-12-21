"""Freeze a follow-up target set before training either continuation."""

import hashlib
import json
import random
from pathlib import Path

from .env import Shop

PLAN = Path("data/extension.json")


def key(asin, labels):
    return " ".join(labels[asin]["instruction"].casefold().split())


def build(shop, count=128):
    labels = json.loads(Path("data/items_ins_v2_1000.json").read_text())
    steps = {str(i): shop.train_ids(37 + i, 4) for i in range(1, 25)}
    used = {shop.goals[idx]["asin"] for group in steps.values() for idx in group}
    for run in Path("runs").glob("*/train_???.jsonl"):
        for line in run.read_text().splitlines():
            used.add(json.loads(line)["asin"])
    excluded = {
        key(a, labels) for a in used | set(shop.split["dev"]) | set(shop.split["test"])
    }
    eligible = {}
    for a in sorted(shop.split["train"]):
        text = key(a, labels)
        if text not in excluded:
            eligible.setdefault(text, []).append(a)
    rng = random.Random(20261221)
    order = rng.sample(sorted(eligible), count)
    ids = [rng.choice(shop.by_asin[rng.choice(eligible[k])]) for k in order]
    blocked = sorted(a for k in order for a in eligible[k])
    assert not used.intersection(blocked)
    return {
        "catalog": shop.digest,
        "base": "runs/pilot_v5",
        "seed": 20261221,
        "eligible": len(eligible),
        "blocked_asins": blocked,
        "goals": ids,
        "training": steps,
        "arms": [0.1, 0.0],
        "end": 24,
    }


def read_plan(shop):
    plan = json.loads(PLAN.read_text())
    if plan["catalog"] != shop.digest:
        raise ValueError("catalog changed")
    return plan


def schedule(shop, step, seed, n):
    ids = shop.train_ids(seed + step, n)
    if PLAN.exists():
        plan = read_plan(shop)
        if any(shop.goals[i]["asin"] in plan["blocked_asins"] for i in ids):
            raise ValueError("scheduled training would reuse a reserved target")
        if (
            seed == 37
            and n == 4
            and step <= plan["end"]
            and ids != plan["training"][str(step)]
        ):
            raise ValueError("sampling schedule changed")
    return ids


def fingerprint():
    return hashlib.sha256(PLAN.read_bytes()).hexdigest()


if __name__ == "__main__":
    with Shop() as shop:
        shop.check()
        current = build(shop)
        if PLAN.exists():
            assert current == read_plan(shop), "plan diverged, refusing to overwrite"
        else:
            with PLAN.open("x") as f:
                f.write(json.dumps(current, indent=2) + "\n")
        print(
            current["eligible"],
            len(current["goals"]),
            len(current["blocked_asins"]),
            fingerprint(),
        )

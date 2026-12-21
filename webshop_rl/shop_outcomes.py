"""Descriptive order outcomes, including discrepancies with the environment score."""

import argparse
import json
from pathlib import Path

from .compare import load
from .env import Shop
from .extension import read_plan


def breakdown(rows, goals):
    counts = {
        "timeout": 0,
        "other_product": 0,
        "wrong_options": 0,
        "correct": 0,
        "full_score": 0,
        "full_score_without_exact_match": 0,
        "exact_match_without_full_score": 0,
    }
    for row in rows:
        goal = goals[row["idx"]]
        if row["asin"] != goal["asin"] or row["task"] != goal["task"].strip():
            raise ValueError("goal mismatch")
        exact = row["bought"] and row["chosen"] == goal["asin"]
        match = exact and all(
            row["options"].get(k) == v for k, v in goal["options"].items()
        )
        if exact != row["exact"] or match != row["options_ok"]:
            raise ValueError("purchase label mismatch")
        if not row["bought"]:
            counts["timeout"] += 1
        elif not exact:
            counts["other_product"] += 1
        elif not match:
            counts["wrong_options"] += 1
        else:
            counts["correct"] += 1
        counts["full_score"] += int(row["won"])
        counts["full_score_without_exact_match"] += int(row["won"] and not match)
        counts["exact_match_without_full_score"] += int(match and not row["won"])
    return {"n": len(rows), **counts}


def report(root, shop):
    plan = read_plan(shop)
    results = {}
    for policy in ("base", "step12", "keep", "remove"):
        data = load(root / "confirm" / (policy + ".jsonl"))
        if set(data) != set(plan["goals"]):
            raise ValueError("unexpected evaluation targets")
        results[policy] = {"all": breakdown(list(data.values()), shop.goals)}
        for flag, key in [(False, "no_options"), (True, "required_options")]:
            rows = [
                r for i, r in data.items() if bool(shop.goals[i]["options"]) == flag
            ]
            results[policy][key] = breakdown(rows, shop.goals)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    with Shop() as shop:
        shop.check()
        data = report(root, shop)
    (root / "outcomes.json").write_text(json.dumps(data, indent=2) + "\n")
    for name, parts in data.items():
        print(name, parts["all"])

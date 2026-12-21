"""Positive and negative controls. Oracle metadata is never provided to the policy."""

import argparse
import json
from pathlib import Path

from .env import Shop


def audit(shop, full=False):
    print(shop.manifest["counts"], shop.digest)
    ids = (
        shop.train_ids(700, 291) + shop.eval_ids["dev"] + shop.eval_ids["test"]
        if full
        else shop.train_ids(700, 32)
    )
    initial = shop.reset([ids[0], ids[0]])
    assert initial[0] == initial[1]
    a, b = shop.step([[0, "search[shoes]"], [1, "click[buy now]"]])
    assert (
        not b["done"] and not b["score"] and b["obs"] == initial[1]["obs"] != a["obs"]
    )
    records = []
    for idx in ids:
        g = shop.goals[idx]
        shop.reset([idx])
        query = g["title"].lower().replace("[", " ").replace("]", " ")
        actions = [
            f"search[{query}]",
            f"click[{g['asin'].lower()}]",
            *[f"click[{v.lower()}]" for v in g["options"].values()],
            "click[buy now]",
        ]
        for act in actions:
            (state,) = shop.step([[0, act]])
            if not state["executable"] or state["done"]:
                break
        records.append(
            {
                "idx": idx,
                "stopped": act,
                "score": state["score"],
                "done": state["done"],
                "price": g["price"],
                "cap": g["cap"],
                "options": g["options"],
                "picked": state["options"],
                "target": state["target_opened"],
                "matched": state["matched_options"],
                "won": state["done"] and state["score"] == 1.0,
            }
        )
    n = sum(r["won"] for r in records)
    print(f"oracle {n}/{len(ids)}")
    Path("reports/oracle_all.json" if full else "reports/oracle.json").write_text(
        json.dumps(records, indent=2)
    )
    assert n / len(ids) >= 0.93, "Inspect goal reachability before training"
    path = Path("data/manifest.json")
    if path.exists():
        shop.check()
    else:
        path.write_text(json.dumps(shop.manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    with Shop() as shop:
        audit(shop, args.all)

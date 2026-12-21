"""Describe how much of a change coincides with making a purchase. No causal claims."""

import argparse
import json
from pathlib import Path

from .compare import load, paired


def purchase_diagnostics(before, after, ids):
    paired(before, after, ids)
    conditional = {}
    for name, policy in (("before", before), ("after", after)):
        bought = [policy[i] for i in ids if policy[i]["bought"]]
        if any(
            policy[i]["score"] or policy[i]["won"]
            for i in ids
            if not policy[i]["bought"]
        ):
            raise ValueError("nonzero score without purchase")
        conditional[name] = {
            "orders": len(bought),
            **{
                key: sum(r[key] for r in bought) / len(bought) if bought else None
                for key in ("score", "won", "exact", "options_ok")
            },
        }
    groups = {}
    for name, a, b in (
        ("both", True, True),
        ("new_orders", False, True),
        ("lost_orders", True, False),
        ("neither", False, False),
    ):
        subset = [
            i for i in ids if before[i]["bought"] == a and after[i]["bought"] == b
        ]
        groups[name] = {
            "tasks": len(subset),
            "before_wins": sum(before[i]["won"] for i in subset),
            "after_wins": sum(after[i]["won"] for i in subset),
            "mean_score_contribution": sum(
                after[i]["score"] - before[i]["score"] for i in subset
            )
            / len(ids),
        }
    return {"conditional_on_purchase": conditional, "paired_purchase_status": groups}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--step", type=int, default=12)
    args = parser.parse_args()
    ids = json.loads(Path("data/manifest.json").read_text())["eval_ids"]
    results = {}
    test_dir = f"test_{args.step:03d}"
    for split, first, last in [
        ("dev", "dev_000", f"dev_{args.step:03d}"),
        ("test", test_dir + "/before", test_dir + "/after"),
    ]:
        a, b = (load(args.run / (name + ".jsonl")) for name in (first, last))
        results[split] = purchase_diagnostics(a, b, ids[split])
    (args.run / f"orders_{args.step:03d}.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    print(results["test"])


if __name__ == "__main__":
    main()

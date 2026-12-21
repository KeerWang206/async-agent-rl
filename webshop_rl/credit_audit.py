"""Recompute GRPO advantages under both coefficients on the exact same logged actions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .learner import credits


def measure(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["idx"]].append(r)
    bucket = {}
    for idx, members in groups.items():
        success = {x["won"] for x in members}
        valid = {t["valid"] for x in members for t in x["turns"]}
        bucket[idx] = (
            "mixed"
            if len(success) > 1
            else ("format_only" if len(valid) > 1 else "constant")
        )
    counters = {}
    for coef, label in ((0.1, "keep"), (0.0, "remove")):
        _, stats = credits(rows, 4, coef)
        c = Counter()
        for r in rows:
            category = bucket[r["idx"]]
            for turn in r["turns"]:
                n = turn["generated"]
                c["tokens"] += n
                c["active_turns"] += int(bool(turn["adv"]))
                c["active_tokens"] += n * int(bool(turn["adv"]))
                c["absolute_advantage_sum"] += n * abs(turn["adv"])
                c[category + "_absolute_advantage_sum"] += n * abs(turn["adv"])
        if stats["active"] != c["active_turns"]:
            raise ValueError("advantage mismatch")
        counters[label] = c
    return counters


def audit(root, arm, first=13, end=24):
    sums = {"keep": Counter(), "remove": Counter()}
    for i in range(first, end + 1):
        p = root / arm / f"train_{i:03d}"
        actual = json.loads(p.with_suffix(".json").read_text())
        measured = measure(
            [
                json.loads(line)
                for line in p.with_suffix(".jsonl").read_text().splitlines()
            ]
        )
        if (
            actual["active"] != measured[arm]["active_turns"]
            or actual["generated"] != measured[arm]["tokens"]
        ):
            raise ValueError(f"cannot replay {p}")
        for label, values in sums.items():
            values.update(measured[label])
    for c in sums.values():
        c["format_only_fraction"] = c["format_only_absolute_advantage_sum"] / max(
            c["absolute_advantage_sum"], 1.0e-20
        )
    return sums


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--end", type=int, default=24)
    a = p.parse_args()
    report = {arm: audit(a.root, arm, end=a.end) for arm in ("keep", "remove")}
    (a.root / f"advantages_{a.end:03d}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report)

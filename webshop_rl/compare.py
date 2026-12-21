"""Fixed-task paired comparison. An episode, never a turn, is the test unit."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .rollout import summarize


def load(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["idx"] in out or r["sample"] != 0:
            raise ValueError("expected one response per target")
        out[r["idx"]] = r
    return out


def paired(before, after, ids):
    if not set(ids) == set(before) == set(after):
        raise ValueError("incomplete eval or task drift")
    for i in ids:
        if any(before[i][k] != after[i][k] for k in ["asin", "task"]):
            raise ValueError(f"task drift at {i}")
    base = [before[i] for i in ids]
    final = [after[i] for i in ids]
    if len({r["asin"] for r in base}) != len(ids):
        raise ValueError("duplicate validation ASIN")
    improved = [i for i in ids if after[i]["won"] and not before[i]["won"]]
    lost = [i for i in ids if before[i]["won"] and not after[i]["won"]]
    n = len(improved) + len(lost)
    p = min(
        1.0,
        2
        * sum(math.comb(n, i) for i in range(min(len(improved), len(lost)) + 1))
        / 2**n,
    )
    rng = np.random.default_rng(2026)
    sample = rng.integers(len(ids), size=(10000, len(ids)))
    intervals = {}
    for key in ["won", "score", "bought", "hit", "opened", "exact", "options_ok"]:
        d = np.array([float(after[i][key]) - float(before[i][key]) for i in ids])
        intervals[key] = {
            "change": float(d.mean()),
            "bootstrap_95": np.quantile(d[sample].mean(1), [0.025, 0.975]).tolist(),
        }
    return {
        "before": summarize(base),
        "after": summarize(final),
        "improved": improved,
        "lost": lost,
        "p_mcnemar_two_sided": p,
        "paired": intervals,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    ids = json.loads(Path("data/manifest.json").read_text())["eval_ids"][args.split]
    result = paired(load(args.before), load(args.after), ids)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(
        args.split,
        "wins",
        result["before"]["wins"],
        result["after"]["wins"],
        "gained/lost",
        len(result["improved"]),
        len(result["lost"]),
        "p",
        result["p_mcnemar_two_sided"],
    )


if __name__ == "__main__":
    main()

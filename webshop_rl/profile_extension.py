"""Rebuild the synchronous critical path and microbatch shapes from rollout logs."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from .learner import batches


def profile_step(row, episodes, budget):
    turns = [turn for episode in episodes for turn in episode["turns"]]
    if (
        len(episodes) != row["n"]
        or len(turns) != row["turns"]
        or sum(t["generated"] for t in turns) != row["generated"]
        or row["retried_backward"]
    ):
        raise ValueError("cannot reconstruct microbatches from these records")
    # Only lengths are stored. Ranges give the exact batcher the shapes without payloads.
    shapes = [
        {"prompt": range(t["context"]), "response": range(t["generated"])}
        for t in turns
    ]
    sizes = []
    padded = 0
    for mb in batches(shapes, budget):
        sizes.append(len(mb))
        padded += len(mb) * max(len(t["prompt"]) + len(t["response"]) - 1 for t in mb)
    if len(sizes) != row["minibatches"]:
        raise ValueError("microbatch schedule changed")
    useful = sum(t["context"] + t["generated"] - 1 for t in turns)
    secs = {
        "generation": row["generate_s"],
        "rollout_other": row["seconds"] - row["generate_s"],
        "update": row["update_s"],
        "publish": row["publish_s"],
        "other": row["iteration_s"]
        - row["seconds"]
        - row["update_s"]
        - row["publish_s"],
    }
    if min(secs.values()) < 0:
        raise ValueError("step timers overlap")
    return {
        "step": row["step"],
        "seconds": secs,
        "microbatch_sizes": sizes,
        "forward_input_tokens": useful,
        "padded_input_tokens": padded,
        "generated": row["generated"],
        "turns": len(turns),
        "zero_adv_tokens": sum(t["generated"] for t in turns if t["adv"] == 0),
        "active_per_round": [
            sum(len(r["turns"]) > i for r in episodes)
            for i in range(max(len(r["turns"]) for r in episodes))
        ],
    }


def profile(path):
    cfg = json.loads((path / "config.json").read_text())["args"]
    data = [json.loads(s) for s in (path / "curve.jsonl").read_text().splitlines()][12:]
    if [d["step"] for d in data] != list(range(13, 25)):
        raise ValueError("expected the complete continuation")
    steps = []
    for d in data:
        log = path / f"train_{d['step']:03d}.jsonl"
        records = [json.loads(s) for s in log.read_text().splitlines()]
        steps.append(profile_step(d, records, cfg["budget"]))
    total = sum(r["iteration_s"] for r in data)
    times = {
        name: sum(s["seconds"][name] for s in steps) for name in steps[0]["seconds"]
    }
    sizes = [size for step in steps for size in step["microbatch_sizes"]]
    rounds = [n for step in steps for n in step["active_per_round"]]
    return {
        "iteration_s_total": total,
        "iteration_s_median": median(d["iteration_s"] for d in data),
        "time_fraction": {k: v / total for k, v in times.items()},
        "microbatch_histogram": dict(Counter(sizes)),
        "padded_fraction": 1
        - sum(s["forward_input_tokens"] for s in steps)
        / sum(s["padded_input_tokens"] for s in steps),
        "zero_adv_token_fraction": sum(s["zero_adv_tokens"] for s in steps)
        / sum(s["generated"] for s in steps),
        "mean_active_per_round": sum(rounds) / len(rounds),
        "steps": steps,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    result = {arm: profile(root / arm) for arm in ("keep", "remove")}
    (root / "profile.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, stats in result.items():
        print(name, {k: v for k, v in stats.items() if k != "steps"})

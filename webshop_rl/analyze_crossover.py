"""Audit both independent streams before comparing matched optimizer steps."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from .crossover import optimized
from .extension import PLAN, fingerprint
from .rollout import summarize

TIMES = ("iteration_s", "rollout_s", "update_s", "publish_s")


def audit_row(row, episodes, plan, side, index, axis=None):
    from .learner import credits

    step = index + 13
    if (
        row["step"] != step
        or row["version"] != step - 1
        or not row["updated"]
        or row["optimized"] != optimized(side, index, axis)
        or row["format_penalty"] != 0.1
    ):
        raise ValueError("unexpected version, placement or reward")
    order = [(idx, n) for idx in plan["training"][str(step)] for n in range(4)]
    if order != [(r["idx"], r["sample"]) for r in episodes]:
        raise ValueError("incomplete GRPO groups or different targets")
    if row["groups"] != 4 or any(row[k] != v for k, v in summarize(episodes).items()):
        raise ValueError("trajectory summary mismatch")
    if any(
        r["asin"] in plan["blocked_asins"]
        or not (1 <= len(r["turns"]) <= 15)
        or (not r["bought"] and len(r["turns"]) != 15)
        for r in episodes
    ):
        raise ValueError("held-out target or premature truncation")
    if not all(math.isfinite(row[k]) and row[k] > 0 for k in TIMES) or not math.isclose(
        row["iteration_s"], sum(row[k] for k in TIMES[1:])
    ):
        raise ValueError("invalid critical path")
    turns = [t for r in episodes for t in r["turns"]]
    logged = [t["adv"] for t in turns]
    replayed, counts = credits(episodes, 4, 0.1)
    if logged != [t["adv"] for t in replayed] or any(
        row[k] != v for k, v in counts.items()
    ):
        raise ValueError("GRPO advantage mismatch")
    row["prompt_tokens"] = sum(t["context"] for t in turns)
    lengths = [[t["generated"] for t in r["turns"]] for r in episodes]
    row["longest_path"] = max(map(sum, lengths))
    row["barrier_path"] = sum(
        max(seq[j] for seq in lengths if j < len(seq))
        for j in range(max(map(len, lengths)))
    )
    return [(r["asin"], r["task"]) for r in episodes]


def summarize_arm(rows):
    total = {
        k: sum(r[k] for r in rows)
        for k in (
            *TIMES,
            "turns",
            "wins",
            "mixed",
            "generated",
            "prompt_tokens",
            "longest_path",
            "barrier_path",
            "groups",
            "n",
        )
    }
    return {
        **total,
        "median_step_s": median(r["iteration_s"] for r in rows),
        "mean_generated_per_turn": total["generated"] / total["turns"],
        "turns_s": total["turns"] / total["rollout_s"],
        "rollout_tokens_s": total["generated"] / total["rollout_s"],
        "train_tokens_s": total["generated"] / total["iteration_s"],
        "groups_hour": total["groups"] * 3600 / total["iteration_s"],
        "mean_logp_mae": mean(r["mae_logp"] for r in rows),
        "max_step_logp_mae": max(r["mae_logp"] for r in rows),
        "mean_clip_rate": mean(r["clip_rate"] for r in rows),
        "kl_only_steps": sum(r["kl_only"] for r in rows),
        "peak_actor_gib": max(r["peak_GiB"] for r in rows),
        "backward_retries": sum(r["retried_backward"] for r in rows),
        **(
            {
                "env_service_s": sum(r["env_service_s"] for r in rows),
                "env_wait_s": sum(r["env_wait_s"] for r in rows),
                "rejoins": sum(r["rejoined_while_decoding"] for r in rows),
                "engine_steps": sum(r["engine_steps"] for r in rows),
                "max_env_batches": max(r["max_env_batches"] for r in rows),
            }
            if "engine_steps" in rows[0]
            else {}
        ),
    }


def analyze(root):
    plan = json.loads(PLAN.read_text())
    cfg = []
    data = []
    identities = []
    for side in (0, 1):
        p = root / str(side)
        m = json.loads((p / "config.json").read_text())
        if m.pop("side") != side or m["plan"] != fingerprint():
            raise ValueError("invalid run provenance")
        cfg.append(m)
        rows = [json.loads(s) for s in (p / "curve.jsonl").read_text().splitlines()]
        if len(rows) != m["steps"] or len(rows) not in (4, 8, 12):
            raise ValueError("incomplete experiment")
        found = []
        for i, r in enumerate(rows):
            records = [
                json.loads(s)
                for s in (p / f"train_{i + 13:03d}.jsonl").read_text().splitlines()
            ]
            if (m["axis"] in ("rollout", "stack") and r["optimized"]) != (
                "engine_steps" in r
            ):
                raise ValueError("rollout implementation mismatch")
            found.append(audit_row(r, records, plan, side, i, m["axis"]))
        data.append(rows)
        identities.append(found)
    if cfg[0] != cfg[1] or identities[0] != identities[1]:
        raise ValueError("unmatched streams")
    pairs = [(x, y) if y["optimized"] else (y, x) for x, y in zip(*data, strict=True)]
    a, b = [summarize_arm(arm) for arm in zip(*pairs, strict=True)]
    report = {
        "axis": cfg[0]["axis"],
        "steps": len(pairs),
        "baseline": a,
        "optimized": b,
        "fraction_reduced": {
            k: 1 - b[k] / a[k] for k in (*TIMES, "generated", "prompt_tokens")
        },
        "faster_steps": {k: sum(y[k] < x[k] for x, y in pairs) for k in TIMES},
        "leave_one_pair_out_reduction": {
            k: [1 - (b[k] - y[k]) / (a[k] - x[k]) for x, y in pairs] for k in TIMES
        },
        "leave_one_pair_out_token_rate_change": {
            k: [
                ((b["generated"] - y["generated"]) / (b[k] - y[k]))
                / ((a["generated"] - x["generated"]) / (a[k] - x[k]))
                - 1
                for x, y in pairs
            ]
            for k in ("iteration_s", "rollout_s")
        },
        "pairs": [
            {
                "step": x["step"],
                "optimized_gpu": int(optimized(1, i, cfg[0]["axis"])),
                **{
                    k: [x[k], y[k]]
                    for k in (*TIMES, "turns", "generated", "prompt_tokens")
                },
            }
            for i, (x, y) in enumerate(pairs)
        ],
    }
    (root / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    result = analyze(parser.parse_args().root)
    print({k: v for k, v in result.items() if k != "pairs"})

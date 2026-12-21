"""Summarize two independent step-12 to step-24 policies and their common dev set."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .analyze_crossover import analyze
from .compare import load, paired
from .extension import PLAN


def run(root):
    summary = analyze(root)
    if summary["axis"] != "stack" or summary["steps"] != 12:
        raise ValueError("expected two 12-update continuations")
    ids = json.loads(Path("data/manifest.json").read_text())["eval_ids"]["dev"]
    base = Path(json.loads(PLAN.read_text())["base"])
    initial = load(base / "dev_012.jsonl")
    dev = []
    traces = []
    for side in (0, 1):
        p = root / str(side)
        if (
            not (p / "COMPLETE").exists()
            or not (p / "actor_024/model.safetensors").exists()
        ):
            raise ValueError("stream incomplete")
        meta = json.loads((p / "dev_final.json").read_text())
        if meta["step"] != 24 or meta["n"] != len(ids):
            raise ValueError("development set drift")
        dev.append(load(p / "dev_final.jsonl"))
        for line in (p / "curve.jsonl").read_text().splitlines():
            row = json.loads(line)
            trace = row.get("checkpointed_layers")
            if not row["retried_backward"] and bool(trace) != bool(side):
                raise ValueError("wrong checkpointing policy")
            if trace:
                if (
                    len(trace) != row["minibatches"]
                    or min(trace) < 0
                    or max(trace) > 28
                ):
                    raise ValueError("incomplete checkpoint decisions")
                traces.extend(trace)
    results = {
        "dev": {
            "base_to_original": paired(initial, dev[0], ids),
            "base_to_optimized": paired(initial, dev[1], ids),
            "original_to_optimized": paired(dev[0], dev[1], ids),
        },
        "mean_checkpointed_layers": mean(traces) if traces else None,
    }
    (root / "development.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print("full step time reduction", summary["fraction_reduced"]["iteration_s"])
    for name, r in results["dev"].items():
        print(name, r["before"]["wins"], r["after"]["wins"], r["p_mcnemar_two_sided"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)

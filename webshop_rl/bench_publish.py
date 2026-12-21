"""Alternate two real actors through both publication paths on one idle GPU."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

from .policy import MODEL
from .rollout import engine


def run(root, out, repeats):
    import torch
    from safetensors.torch import load_file
    from vllm import SamplingParams

    from .learner import Learner
    from .publication import SharedActor

    if torch.cuda.device_count() != 1 or repeats < 2:
        raise ValueError("need one visible GPU and at least two repetitions")
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    llm = engine(MODEL, colocate=True)
    learner = Learner(MODEL, 1e-6, device="cuda:0")
    plan = json.loads((root / "plan.json").read_text())
    paths = {
        "step12": Path(plan["base"]) / "actor_012",
        "step24": root / "keep" / "actor_024",
    }
    params = dict(learner.actor.named_parameters())
    versions = {
        key: load_file(str(p / "model.safetensors"), device="cuda:0")
        for key, p in paths.items()
    }
    if any(state.keys() != params.keys() for state in versions.values()):
        raise ValueError("incomplete checkpoint")
    prompts = [
        "Choose an action. Find a blue notebook. Available actions: search[query].",
        "Find a garden hose, 25 feet, under $50. Action:",
    ]
    probes = {}
    rows = []

    def refresh(method, version, pair, slot):
        with torch.no_grad():
            for name, value in versions[version].items():
                params[name].copy_(value)
        torch.cuda.synchronize()
        tic = time.perf_counter()
        torch.cuda.empty_cache()
        count = learner.publish(llm, slot)
        elapsed = time.perf_counter() - tic
        if count != 198:
            raise RuntimeError("incomplete worker refresh")
        (digest,) = llm.collective_rpc("webshop_actor_digest")
        outputs = llm.generate(
            prompts,
            SamplingParams(temperature=0.0, max_tokens=16),
            use_tqdm=False,
        )
        tokens = [list(r.outputs[0].token_ids) for r in outputs]
        identity = {"digest": digest, "tokens": tokens}
        if probes.setdefault(version, identity) != identity:
            raise RuntimeError("worker parameter or greedy output mismatch")
        record = {
            "method": method,
            "version": version,
            "pair": pair,
            "seconds": elapsed,
            "loaded": count,
            "digest": digest,
        }
        print(record, flush=True)
        rows.append(record)
        with (out / "trials.jsonl").open("a") as f:
            print(json.dumps(record), file=f)

    with SharedActor() as slot:
        methods = [("fresh", None), ("reuse", slot)]
        # First complete pair per method is warm-up including slot creation.
        for pair in range(repeats + 1):
            for name, buffer in methods if pair % 2 == 0 else reversed(methods):
                for version in paths:
                    refresh(name, version, pair, buffer)
    if probes["step12"]["digest"] == probes["step24"]["digest"]:
        raise RuntimeError("worker did not change versions")
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "models": {k: str(v) for k, v in paths.items()},
        "repeats": repeats,
        "probes": probes,
    }
    for name, _ in methods:
        times = [x["seconds"] for x in rows if x["method"] == name and x["pair"]]
        summary[name] = {
            "n": len(times),
            "median_s": median(times),
            "min_s": min(times),
            "max_s": max(times),
            "first_s": next(x["seconds"] for x in rows if x["method"] == name),
        }
    summary["median_speedup"] = (
        summary["fresh"]["median_s"] / summary["reuse"]["median_s"]
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print({k: v for k, v in summary.items() if k != "probes"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    run(args.root, args.out, args.repeats)

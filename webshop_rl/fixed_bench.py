"""Replay actual action tokens at a frozen policy and compare unscaled gradients."""

import argparse
import json
import math
import time
from pathlib import Path
from statistics import mean

import torch

from .capture import read_batch
from .checkpoint import restore
from .learner import Learner, credits
from .planner import Plan
from .policy import MODEL


def compare_grad(pairs, device):
    sums = torch.zeros(4, dtype=torch.float64, device=device)
    for x, y in pairs:
        if x.shape != y.shape:
            raise ValueError("gradient shape mismatch")
        for a, b in zip(
            x.reshape(-1).split(1 << 21), y.reshape(-1).split(1 << 21), strict=True
        ):
            a = a.to(device, dtype=torch.float32)
            b = b.to(device, dtype=torch.float32)
            sums += torch.stack(
                [
                    a.square().sum(),
                    b.square().sum(),
                    (a * b).sum(),
                    (a - b).square().sum(),
                ]
            )
    return sums


def errors(sums):
    aa, bb, ab, dd = sums.tolist()
    if not all(map(math.isfinite, (aa, bb, ab, dd))) or min(aa, bb) <= 0:
        raise ValueError("invalid gradient")
    return {
        "cosine": ab / math.sqrt(aa * bb),
        "relative_l2": math.sqrt(dd / aa),
        "norm": math.sqrt(bb),
    }


def run(src, out):
    out.mkdir(exist_ok=False)
    torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
    trainer = Learner(MODEL, 1e-6, device="cuda:0")
    trainer.actor.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    parent = Path(json.loads((src / "manifest.json").read_text())["parent"])
    snap = torch.load(
        parent / "latest.pt", map_location="cpu", mmap=True, weights_only=True
    )
    if snap["updates"] != 12 or snap["step"] != 12:
        raise ValueError("need original step 12")
    restore(trainer, snap)
    del snap
    print("restored", flush=True)
    results = []
    for step in (13, 14, 15):
        turns, stats = credits(read_batch(src, step), 4)
        total = sum(len(t["response"]) for t in turns)
        if step == 13:
            trainer._backward(turns[:8], total, 3072, None)
        other = ["wide", "adaptive", "same"]
        i = step - 13
        for name in ["base", *other[i:], *other[:i]]:
            budget = {
                "base": 3072,
                "wide": 6144,
                "same": Plan(3072),
                "adaptive": Plan(6144),
            }[name]
            trainer.actor.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            tic = time.perf_counter()
            values, n = trainer._backward(turns, total, budget, None)
            torch.cuda.synchronize()
            secs = time.perf_counter() - tic
            peak = torch.cuda.max_memory_allocated() / 2**30
            record = {
                "batch": step,
                "method": name,
                "tokens": total,
                "loss": values[0],
                "kl": values[1],
                "mae": values[2],
                "seconds": secs,
                "peak_gib": peak,
                "batches": n,
                "mixed": stats["mixed"],
                "checkpointed": mean(budget.trace) if isinstance(budget, Plan) else 28,
            }
            if name == "base":
                baseline = {
                    k: p.grad.cpu() for k, p in trainer.actor.named_parameters()
                }
                if step == 13:
                    torch.save(baseline, out / "grad13.pt")
            else:
                record.update(
                    errors(
                        compare_grad(
                            (
                                (baseline[k], p.grad)
                                for k, p in trainer.actor.named_parameters()
                            ),
                            trainer.device,
                        )
                    )
                )
            print(record, flush=True)
            results.append(record)
            with (out / "records.jsonl").open("a") as f:
                print(json.dumps(record, allow_nan=False), file=f)
        del baseline
    (out / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.src, args.out)

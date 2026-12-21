"""Exercise the same restore entry point as training in a temporary directory on CPU."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from .checkpoint import resume
from .learner import Learner
from .policy import MODEL


def check(source):
    meta = json.loads((source / "config.json").read_text())
    if meta["revision"] != Path(MODEL, "REVISION").read_text().strip():
        raise ValueError("base revision no longer matches")
    learner = Learner(MODEL, meta["args"]["lr"], device="cpu")
    with tempfile.TemporaryDirectory() as tmp:
        step, updates, mixed = resume(source, Path(tmp), learner, meta)
        rows = Path(tmp, "curve.jsonl").read_text().splitlines()
        if len(rows) != step or (
            step and json.loads(rows[-1])["next_version"] != updates
        ):
            raise ValueError("curve discontinuity")
    total = 0
    for w, p in zip(learner.master, learner.params, strict=True):
        if updates:
            moments = learner.opt.state[w]
            if int(moments["step"].item()) != updates:
                raise ValueError("optimizer step discontinuity")
            for k in ("exp_avg", "exp_avg_sq"):
                if moments[k].shape != w.shape or moments[k].dtype != torch.float32:
                    raise ValueError("invalid moment shape/dtype")
        for x, y in zip(
            w.detach().view(-1).split(2**20),
            p.detach().view(-1).split(2**20),
            strict=True,
        ):
            if not torch.isfinite(x).all() or not torch.equal(x.bfloat16(), y):
                raise ValueError("inconsistent reconstructed weights")
        total += p.numel()
    return {
        "restored_on": "cpu",
        "step": step,
        "next_step": step + 1,
        "updates": updates,
        "mixed": mixed,
        "tensors": len(learner.params),
        "parameters": total,
        "master_cast_matches_actor": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = check(args.run)
    (args.run / f"resume_{result['step']:03d}_cpu.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)

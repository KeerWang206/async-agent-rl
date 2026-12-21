"""Verify an atomic trainer snapshot against its exported actor on CPU."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def verify(run):
    data = torch.load(
        run / "latest.pt", map_location="cpu", weights_only=True, mmap=True
    )
    step = data["step"]
    cfg = json.loads((run / "config.json").read_text())
    if cfg != data["config"] or data["schema"] != 1:
        raise ValueError("run metadata mismatch")
    curve = [
        json.loads(line) for line in (run / "curve.jsonl").read_text().splitlines()
    ][:step]
    if (
        len(curve) != step
        or sum(r["updated"] for r in curve) != data["updates"]
        or sum(r["mixed"] for r in curve) != data["mixed"]
    ):
        raise ValueError("curve mismatch")
    names = data["names"]
    indices = [
        j for group in data["optimizer"]["param_groups"] for j in group["params"]
    ]
    state = data["optimizer"]["state"]
    count = 0
    path = run / f"actor_{step:03d}" / "model.safetensors"
    with safe_open(str(path), framework="pt") as model:
        if set(names) != set(model.keys()):
            raise ValueError("exported parameter names differ")
        for k, i, w in zip(names, indices, data["master"], strict=True):
            if w.dtype != torch.float32 or state[i]["step"].item() != data["updates"]:
                raise ValueError(f"unexpected master or step {k}")
            ref = model.get_tensor(k)
            if ref.shape != w.shape or ref.dtype != torch.bfloat16:
                raise ValueError(f"unexpected actor shape or dtype {k}")
            for x, y in zip(
                w.view(-1).split(2**20), ref.view(-1).split(2**20), strict=True
            ):
                if not torch.isfinite(x).all() or not torch.equal(x.bfloat16(), y):
                    raise ValueError(f"inconsistent actor {k}")
            for field in ("exp_avg", "exp_avg_sq"):
                m = state[i][field]
                if (
                    m.shape != w.shape
                    or m.dtype != w.dtype
                    or any(not torch.isfinite(a).all() for a in m.view(-1).split(2**20))
                ):
                    raise ValueError(f"invalid {field} {k}")
            count += w.numel()
    return {
        "step": step,
        "updates": data["updates"],
        "tensors": len(names),
        "parameters": count,
        "master_cast_matches_actor": True,
        "adam_finite": True,
        "cuda_rng_states": len(data["cuda_rng"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    dest = p.parse_args().run
    report = verify(dest)
    print(report)
    (dest / f"state_{report['step']:03d}_verification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

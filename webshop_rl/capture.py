"""Collect replayable on-policy actions without updating the policy."""

import argparse
import hashlib
import json
from pathlib import Path

from .env import Shop
from .extension import fingerprint, read_plan, schedule
from .pipeline import collect_pipeline
from .rollout import engine, save


def capture(out):
    out.mkdir(parents=True, exist_ok=False)
    with Shop() as shop:
        shop.check()
        parent = Path(read_plan(shop)["base"])
        policy = parent / "actor_012"
        llm = engine(policy, colocate=True)
        hashes = {}
        for step in (13, 14, 15):
            goals = schedule(shop, step, 37, 4)
            rows, stats = collect_pipeline(
                llm,
                shop,
                goals,
                group_size=4,
                train=True,
                seed=1000000 * step + 37,
                label=f"batch{step}",
            )
            p = out / f"batch{step}"
            save(p, rows, stats, policy=str(policy), goals=goals)
            path = p.with_suffix(".tokens")
            path.write_text(json.dumps(rows, allow_nan=False))
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (out / "manifest.json").write_text(
            json.dumps(
                {
                    "parent": str(parent),
                    "policy": str(policy),
                    "plan": fingerprint(),
                    "files": hashes,
                },
                indent=2,
            )
            + "\n"
        )


def read_batch(root, step):
    manifest = json.loads((root / "manifest.json").read_text())
    p = root / f"batch{step}.tokens"
    raw = p.read_bytes()
    if (
        manifest["plan"] != fingerprint()
        or hashlib.sha256(raw).hexdigest() != manifest["files"][p.name]
    ):
        raise ValueError("batch provenance mismatch")
    return json.loads(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    capture(parser.parse_args().out)

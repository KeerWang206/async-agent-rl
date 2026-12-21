"""Run the four locked policies on the same reserved goals, without training."""

import argparse
import json
from pathlib import Path

from .env import Shop
from .extension import PLAN, fingerprint, key, read_plan
from .policy import MODEL
from .rollout import collect, engine, save


def validate_arms(root, shop):
    plan = read_plan(shop)
    if (root / "plan.json").read_bytes() != PLAN.read_bytes():
        raise ValueError("plan changed after launch")
    labels = json.loads(Path("data/items_ins_v2_1000.json").read_text())
    held = {key(shop.goals[i]["asin"], labels) for i in plan["goals"]}
    if len(held) != len(plan["goals"]) or len(held) != 128:
        raise ValueError("reserved goals overlap")
    for arm, coef in (("keep", 0.1), ("remove", 0.0)):
        path = root / arm
        cfg = json.loads((path / "config.json").read_text())
        if (
            cfg["plan"] != fingerprint()
            or cfg["args"]["arm"] != arm
            or cfg["format_penalty"] != coef
        ):
            raise ValueError("arm mismatch")
        if cfg["catalog"] != shop.digest or cfg["args"]["steps"] != plan["end"]:
            raise ValueError("unexpected task catalog or endpoint")
        curve = [
            json.loads(line) for line in (path / "curve.jsonl").read_text().splitlines()
        ]
        if len(curve) != plan["end"]:
            raise ValueError("incomplete training")
        for step, metric in enumerate(curve, 1):
            if metric["next_version"] != step or metric["step"] != step:
                raise ValueError("optimizer version gap")
            if step > 12 and metric["format_penalty"] != coef:
                raise ValueError("intervention changed")
            records = [
                json.loads(line)
                for line in (path / f"train_{step:03d}.jsonl").read_text().splitlines()
            ]
            expected = [
                (idx, s) for idx in plan["training"][str(step)] for s in range(4)
            ]
            if [(r["idx"], r["sample"]) for r in records] != expected:
                raise ValueError("different rollout tasks")
            for r in records:
                goal = shop.goals[r["idx"]]
                if (
                    key(r["asin"], labels) in held
                    or r["asin"] != goal["asin"]
                    or r["task"] != goal["task"].strip()
                ):
                    raise ValueError("training task drift or overlap")
        if not (path / "actor_024/model.safetensors").is_file():
            raise ValueError("missing checkpoint")
    return plan


def run(root, arm):
    out = root / "confirm"
    out.mkdir(exist_ok=True)
    with Shop() as shop:
        shop.check()
        plan = validate_arms(root, shop)
        initial = (
            ("base", Path(MODEL))
            if arm == "keep"
            else ("step12", Path(plan["base"]) / "actor_012")
        )
        models = [initial, (arm, root / arm / "actor_024")]
        llm = engine(models[0][1])
        for i, (name, path) in enumerate(models):
            if (out / (name + ".json")).exists():
                raise ValueError(f"already evaluated {name}")
            if i:
                (count,) = llm.collective_rpc(
                    "webshop_load_actor",
                    args=(str((path / "model.safetensors").resolve()),),
                )
                if count != 198 or not llm.reset_prefix_cache():
                    raise ValueError("actor refresh failed")
            rows, timing = collect(
                llm,
                shop,
                plan["goals"],
                seed=2026,
                max_tokens=512,
                temperature=0.4,
                label=name,
            )
            save(
                out / name,
                rows,
                timing,
                policy=name,
                model=str(path),
                catalog=shop.digest,
                plan=fingerprint(),
                seed=2026,
                max_tokens=512,
                temperature=0.4,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=("keep", "remove"))
    a = p.parse_args()
    run(a.root, a.arm)

"""Disposable independent GRPO streams. One real publication per optimizer update."""

import argparse
import json
import time
from pathlib import Path

from .env import Shop
from .extension import fingerprint, read_plan, schedule
from .policy import MODEL
from .rollout import collect, engine, save


def optimized(side, index, axis=None):
    if axis == "stack":
        return bool(side)
    return bool(side ^ (index % 4 in (1, 2)))


def run(root, side, axis, steps):
    import torch

    from .checkpoint import Pause, StopRequest, restore, snapshot
    from .learner import Learner
    from .planner import Plan
    from .publication import SharedActor

    out = root / str(side)
    managed = axis == "stack" and (root / "job.txt").is_file()
    out.mkdir(exist_ok=managed)
    if managed and (out / "COMPLETE").exists():
        return
    stop = StopRequest(root)
    if managed:
        stop.file = root / "YIELD"
    with Shop() as shop, SharedActor() as slot:
        shop.check()
        state = torch.load(
            Path(read_plan(shop)["base"]) / "latest.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        if (
            torch.cuda.device_count() != 1
            or state["step"] != 12
            or state["updates"] != 12
            or state["config"]["catalog"] != shop.digest
            or state["config"]["revision"]
            != Path(MODEL, "REVISION").read_text().strip()
        ):
            raise ValueError("unexpected launch settings")
        cfg = state["config"]["args"]
        meta = {
            "side": side,
            "axis": axis,
            "steps": steps,
            "plan": fingerprint(),
            "gpu": torch.cuda.get_device_name(0),
            "config": cfg,
        }
        completed = 12
        mixed = state["mixed"]
        if managed and (out / "latest.pt").exists():
            state = torch.load(
                out / "latest.pt", map_location="cpu", weights_only=True, mmap=True
            )
            if state["config"] != meta or state["updates"] != state["step"]:
                raise ValueError("paused stream mismatch")
            completed = state["step"]
            mixed = state["mixed"]
        if managed:
            curve = out / "curve.jsonl"
            records = (
                list(map(json.loads, curve.read_text().splitlines()))
                if curve.exists()
                else []
            )
            if [r["step"] for r in records] != list(range(13, completed + 1)):
                raise ValueError("refusing to append to incomplete stream")
            if stop.file.exists():
                return
        (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
        llm = engine(MODEL, colocate=True)
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
        if managed and stop.file.exists():
            return
        learner = Learner(MODEL, cfg["lr"], device="cuda:0")
        learner.actor.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        restore(learner, state)
        del state
        if learner.publish(llm, slot) != 198:
            raise RuntimeError("initial publication failed")
        stop.install()
        try:
            step = completed
            for j in range(completed - 12, steps):
                stop.check()
                step = 13 + j
                use = optimized(side, j, axis)
                transport = (
                    slot if axis not in ("publication", "stack") or use else None
                )
                collector = collect
                if axis in ("rollout", "stack") and use:
                    from .pipeline import collect_pipeline

                    collector = collect_pipeline
                label = f"train_{step:03d}"
                tic = time.perf_counter()
                goals = schedule(shop, step, cfg["seed"], cfg["groups"])
                rows, timing = collector(
                    llm,
                    shop,
                    goals,
                    group_size=cfg["size"],
                    train=True,
                    seed=1000000 * step + cfg["seed"],
                    max_tokens=cfg["max_tokens"],
                    label=label,
                    check_stop=stop.check,
                )
                ready = time.perf_counter()
                info = learner.run(
                    rows,
                    cfg["size"],
                    Plan(cfg["budget"], 8.0)
                    if use and axis == "stack"
                    else cfg["budget"],
                    check_stop=stop.check,
                    format_penalty=0.1,
                    always_step=True,
                )
                trained = time.perf_counter()
                torch.cuda.empty_cache()
                if not info["updated"] or learner.publish(llm, transport) != 198:
                    raise RuntimeError("failed update")
                end = time.perf_counter()
                summary = save(
                    out / label,
                    rows,
                    timing,
                    step=step,
                    version=step - 1,
                    optimized=use,
                    iteration_s=end - tic,
                    rollout_s=ready - tic,
                    update_s=trained - ready,
                    publish_s=end - trained,
                    **info,
                )
                with (out / "curve.jsonl").open("a") as f:
                    print(json.dumps(summary, allow_nan=False), file=f)
                completed = step
                mixed += info["mixed"]
            if axis == "stack":
                stop.check()
                learner.save(out / f"actor_{step:03d}")
                rows, timing = collect(
                    llm,
                    shop,
                    shop.eval_ids["dev"],
                    label="dev_final",
                    check_stop=stop.check,
                )
                save(out / "dev_final", rows, timing, step=step, catalog=shop.digest)

            (out / "COMPLETE").touch()
        except Pause:
            if not managed:
                raise
            if not stop.file.exists():
                (root / "PAUSE").touch()
                stop.file.touch()
            print("pausing at complete update", completed, flush=True)
            if completed > 12:
                return snapshot(learner, meta, completed, completed, mixed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("side", type=int, choices=[0, 1])
    parser.add_argument("axis", choices=["publication", "rollout", "stack"])
    parser.add_argument("steps", type=int, choices=[4, 8, 12])
    a = parser.parse_args()
    saved = run(a.root, a.side, a.axis, a.steps)
    if saved is not None:
        import gc

        import torch

        from .checkpoint import write_snapshot

        gc.collect()
        torch.cuda.empty_cache()
        write_snapshot(a.root / str(a.side), saved)

"""Time a normal online step, then repeat its publication with the other transport."""

import argparse
import json
import time
from pathlib import Path

from .env import Shop
from .extension import fingerprint, read_plan, schedule
from .policy import MODEL
from .rollout import collect, engine, save


def bench(out):
    import torch

    from .checkpoint import StopRequest, restore
    from .learner import Learner
    from .publication import SharedActor

    if torch.cuda.device_count() != 1:
        raise ValueError("this benchmark uses one GPU")
    out.mkdir(parents=True, exist_ok=False)
    stop = StopRequest(out)
    with Shop() as shop, SharedActor() as slot:
        shop.check()
        parent = Path(read_plan(shop)["base"])
        state = torch.load(
            parent / "latest.pt", map_location="cpu", weights_only=True, mmap=True
        )
        if (
            state["step"] != 12
            or state["updates"] != 12
            or state["config"]["catalog"] != shop.digest
            or state["config"]["revision"]
            != Path(MODEL, "REVISION").read_text().strip()
        ):
            raise ValueError("wrong initial state")
        cfg = state["config"]["args"]
        llm = engine(MODEL, colocate=True)
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
        learner = Learner(MODEL, cfg["lr"], device="cuda:0")
        learner.actor.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        restore(learner, state)
        del state
        if learner.publish(llm, slot) != 198:
            raise RuntimeError("initial publication failed")
        stop.install()
        snapshots = []
        paths = {"fresh": None, "reuse": slot}
        for step, first in enumerate(["fresh", "reuse", "reuse", "fresh"], 13):
            stop.check()
            label = f"train_{step:03d}"
            tic = time.perf_counter()
            ids = schedule(shop, step, cfg["seed"], cfg["groups"])
            rows, stats = collect(
                llm,
                shop,
                ids,
                group_size=cfg["size"],
                train=True,
                seed=1000000 * step + cfg["seed"],
                label=label,
                max_tokens=cfg["max_tokens"],
                check_stop=stop.check,
            )
            save(out / label, rows, stats, step=step, policy_version=step - 1)
            info = learner.run(
                rows,
                cfg["size"],
                cfg["budget"],
                check_stop=stop.check,
                format_penalty=0.1,
                always_step=True,
            )
            ready = time.perf_counter()
            record = {
                "step": step,
                "first": first,
                "common_s": ready - tic,
                "generation_s": stats["generate_s"],
                "update": info,
            }
            # Only the first delivery belongs to the real, directly timed iteration.
            # The second load reuses the same actor. No further optimizer step.
            for i, name in enumerate([first, "reuse" if first == "fresh" else "fresh"]):
                start = time.perf_counter()
                torch.cuda.empty_cache()
                count = learner.publish(llm, paths[name])
                end = time.perf_counter()
                if count != 198:
                    raise RuntimeError("partial worker refresh")
                record[name + "_s"] = end - start
                if i == 0:
                    record["observed_iteration_s"] = end - tic
                (digest,) = llm.collective_rpc("webshop_actor_digest")
                if record.setdefault("digest", digest) != digest:
                    raise RuntimeError("same-step parameter mismatch")
            if any(r["digest"] == record["digest"] for r in snapshots):
                raise RuntimeError("stale actor")
            snapshots.append(record)
            save(out / label, rows, stats, **record)
            with (out / "pairs.jsonl").open("a") as f:
                print(json.dumps(record), file=f)
        result = summarize(snapshots)
        result.update(
            parent=str(parent), gpu=torch.cuda.get_device_name(0), plan=fingerprint()
        )
        (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)


def summarize(records):
    common = sum(r["common_s"] for r in records)
    fresh = sum(r["fresh_s"] for r in records)
    reuse = sum(r["reuse_s"] for r in records)
    return {
        "steps": len(records),
        "common_s": common,
        "fresh_total_publish_s": fresh,
        "reuse_total_publish_s": reuse,
        "estimated_step_time_reduction": (fresh - reuse) / (common + fresh),
        "observed_first_delivery_iterations": {
            name: [r["observed_iteration_s"] for r in records if r["first"] == name]
            for name in ("fresh", "reuse")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    bench(parser.parse_args().out)

"""Synchronous online WebShop GRPO. A complete group never crosses versions."""

import argparse
import json
import random
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

from .env import Shop
from .policy import MODEL
from .rollout import collect, engine, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--baseline", type=Path)
    source.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--every", type=int, default=6)
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--size", type=int, default=4)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument(
        "--activation-gib",
        type=float,
        help="Optional selective checkpointing allowance for Qwen2.5-1.5B",
    )
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--dev-limit", type=int)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--reuse-publish-slot", action="store_true")
    p.add_argument(
        "--pipeline-rollout",
        action="store_true",
        help="Advance training trajectories independently within one policy batch",
    )
    p.add_argument(
        "--arm",
        choices=("keep", "remove"),
        help="Continuation from the same step-12 trainer snapshot",
    )
    p.add_argument(
        "--colocate", action="store_true", help="One GPU for both vLLM and the actor"
    )
    args = p.parse_args()
    if args.arm and not args.resume:
        p.error("a continuation requires a step-12 checkpoint")
    penalty = 0.0 if args.arm == "remove" else 0.1
    if (
        not 0 < args.max_tokens <= 512
        or args.groups < 1
        or args.size < 2
        or min(args.every, args.steps) < 1
    ):
        p.error("invalid generation or group settings")
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=False)
    import torch
    import transformers
    import verl
    import vllm

    from .checkpoint import Checkpoints, Pause, StopRequest, resume
    from .extension import fingerprint, read_plan, schedule
    from .learner import Learner
    from .pipeline import collect_pipeline
    from .planner import Plan
    from .publication import SharedActor

    collect_train = collect_pipeline if args.pipeline_rollout else collect

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    assert torch.cuda.device_count() == (1 if args.colocate else 2)
    with (
        Shop() as shop,
        SharedActor() if args.reuse_publish_slot else nullcontext() as slot,
    ):
        shop.check()
        if args.arm:
            plan = read_plan(shop)
            parent = json.loads((args.resume / "config.json").read_text())
            if (
                not parent["args"].get("arm")
                and args.resume.resolve() != Path(plan["base"]).resolve()
            ):
                raise ValueError("both arms must branch from the same checkpoint")
        meta = {
            "plan": fingerprint() if args.arm else None,
            "format_penalty": penalty,
            "catalog": shop.digest,
            "revision": Path(MODEL, "REVISION").read_text().strip(),
            "versions": {
                "torch": torch.__version__,
                "vllm": vllm.__version__,
                "transformers": transformers.__version__,
                "verl": verl.__version__,
            },
            "devices": [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ],
            "args": {
                **vars(args),
                "baseline": str(args.baseline) if args.baseline else None,
                "resume": str(args.resume) if args.resume else None,
            },
        }
        (dest / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps(meta), flush=True)
        llm = engine(MODEL, args.eager, args.colocate)
        stop = StopRequest(dest)

        def evaluate(step):
            label = f"dev_{step:03d}"
            rows, timing = collect(
                llm,
                shop,
                shop.eval_ids["dev"][: args.dev_limit],
                label=label,
                max_tokens=args.max_tokens,
                check_stop=stop.check,
            )
            return save(dest / label, rows, timing, step=step, catalog=shop.digest)

        if args.baseline:
            old = json.loads((args.baseline / "config.json").read_text())
            for key in ("catalog", "revision", "versions"):
                assert old[key] == meta[key]
            for key in ("max_tokens", "dev_limit", "eager"):
                assert old["args"][key] == meta["args"][key]
            for name in ("dev_000.json", "dev_000.jsonl"):
                shutil.copyfile(args.baseline / name, dest / name)
        elif not args.resume:
            evaluate(0)
        # vLLM runs in its own process. Set expandable segments only on the trainer.
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
        learner = Learner(
            MODEL, args.lr, device="cuda:0" if args.colocate else "cuda:1"
        )
        if args.colocate or args.activation_gib is not None:
            learner.actor.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        completed = 0
        total_mixed = updates = 0
        if args.resume:
            completed, updates, total_mixed = resume(args.resume, dest, learner, meta)
            if (
                args.arm
                and not parent["args"].get("arm")
                and (completed, updates) != (12, 12)
            ):
                raise ValueError("unexpected branch point")
        print("synchronized", completed, learner.publish(llm, slot), flush=True)
        checkpoints = Checkpoints(dest)
        stop.install()
        starting_updates = updates

        def save_progress():
            checkpoints.submit(learner, meta, completed, updates, total_mixed)

        try:
            if (
                completed
                and (completed % args.every == 0 or completed == args.steps)
                and not (dest / f"dev_{completed:03d}.json").is_file()
            ):
                learner.save(dest / f"actor_{completed:03d}")
                evaluate(completed)
            for step in range(completed + 1, args.steps + 1):
                stop.check()
                label = f"train_{step:03d}"
                start = time.perf_counter()
                goals = (
                    schedule(shop, step, args.seed, args.groups)
                    if args.arm
                    else shop.train_ids(args.seed + step, args.groups)
                )
                episodes, timing = collect_train(
                    llm,
                    shop,
                    goals,
                    group_size=args.size,
                    train=True,
                    seed=1000000 * step + args.seed,
                    label=label,
                    max_tokens=args.max_tokens,
                    check_stop=stop.check,
                )
                save(dest / label, episodes, timing, step=step, policy_version=updates)
                tic = time.perf_counter()
                info = learner.run(
                    episodes,
                    args.size,
                    Plan(args.budget, args.activation_gib)
                    if args.activation_gib is not None
                    else args.budget,
                    check_stop=stop.check,
                    format_penalty=penalty,
                    always_step=bool(args.arm),
                )
                update_s = time.perf_counter() - tic
                print("optimizer", step, info, update_s, flush=True)
                tic = time.perf_counter()
                if info["updated"]:
                    if args.colocate:
                        torch.cuda.empty_cache()
                    info["loaded"] = learner.publish(llm, slot)
                    updates += 1
                total_mixed += info["mixed"]
                extra = {
                    "update_s": update_s,
                    "publish_s": time.perf_counter() - tic,
                    "iteration_s": time.perf_counter() - start,
                }
                summary = save(
                    dest / label,
                    episodes,
                    timing,
                    step=step,
                    next_version=updates,
                    **info,
                    **extra,
                )
                with (dest / "curve.jsonl").open("a") as f:
                    print(json.dumps(summary), file=f)
                completed = step
                stop.check()
                # Persist the first successful update, even before the first evaluation.
                if info["updated"] and updates == starting_updates + 1:
                    save_progress()
                if step >= 4 and total_mixed == 0:
                    save_progress()
                    print(
                        "STOP: no mixed purchase outcomes in the first four batches",
                        flush=True,
                    )
                    break
                if step % args.every == 0 or step == args.steps:
                    save_progress()
                    learner.save(dest / f"actor_{step:03d}")
                    evaluate(step)
        except Pause:
            print("pause requested at completed step", completed, flush=True)
            save_progress()
            (dest / "paused.json").write_text(
                json.dumps({"completed": completed, "updates": updates})
            )
            return
        finally:
            checkpoints.close()
        print("finished", {"updates": updates, "mixed": total_mixed}, flush=True)


if __name__ == "__main__":
    main()

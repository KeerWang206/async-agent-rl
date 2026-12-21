"""Two-rank FSDP2 replay. Compute advantages before slicing trajectory turns."""

import argparse
import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from transformers import AutoModelForCausalLM

from .capture import read_batch
from .fixed_bench import compare_grad, errors
from .learner import batches, credits, logp, objective, pack
from .planner import Plan
from .policy import MODEL


@contextmanager
def collective_counts():
    """Count FSDP2 tensor collectives without timing async kernels on the host."""
    counts = Counter()

    def wrap(name):
        fn = getattr(dist, name)

        def call(*args, **kwargs):
            input_tensor = (
                args[1]
                if len(args) > 1
                else kwargs.get("input", kwargs.get("input_tensor"))
            )
            counts[name] += 1
            counts[name + "_input_bytes"] += (
                input_tensor.numel() * input_tensor.element_size()
            )
            return fn(*args, **kwargs)

        return call

    with (
        patch.object(dist, "all_gather_into_tensor", wrap("all_gather_into_tensor")),
        patch.object(dist, "reduce_scatter_tensor", wrap("reduce_scatter_tensor")),
    ):
        yield counts


def distribute(turns, budget):
    work = list(batches(turns, budget))
    if not work:
        raise ValueError("empty global batch")

    def cost(mb):
        width = max(len(t["prompt"]) + len(t["response"]) - 1 for t in mb)
        return width * len(mb) + 3 * sum(len(t["response"]) for t in mb)

    work.sort(key=cost, reverse=True)
    bins = [[], []]
    loads = [0, 0]
    if len(work) % 2:
        # Preserve every real tensor shape. A zero-loss dummy participates in
        # the same FSDP collectives but contributes no tokens to the denominator.
        work.append(None)
    for a, b in zip(work[::2], work[1::2], strict=True):
        rank = int(loads[0] > loads[1])
        for i, mb in [(rank, a), (1 - rank, b)]:
            bins[i].append(mb)
            if mb:
                loads[i] += cost(mb)
    return bins


class Actor(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, ids, row, prev, y):
        return logp(self.net, ids, row, prev, y)


def local(t, rank):
    return t.chunk(2, dim=0)[rank]


def initialize(src, device, rank):
    parent = Path(json.loads((src / "manifest.json").read_text())["parent"])

    def build(path):
        return AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device)

    ref = build(MODEL).eval().requires_grad_(False)
    actor = Actor(build(parent / "actor_012")).train()
    actor.net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    for layer in actor.net.model.layers:
        fully_shard(layer, reshard_after_forward=True)
    fully_shard(actor, reshard_after_forward=True)
    state = torch.load(
        parent / "latest.pt", map_location="cpu", mmap=True, weights_only=True
    )
    params = dict(actor.net.named_parameters())
    if state["step"] != 12 or list(params) != state["names"]:
        raise ValueError("initial actor mismatch")
    master = [local(w, rank).to(device).requires_grad_() for w in state["master"]]
    for p, w in zip(params.values(), master, strict=True):
        if not torch.equal(p.to_local(), w.bfloat16()):
            raise ValueError("inconsistent local weight")
    opt = torch.optim.AdamW(master, lr=1e-6, fused=True)
    original = state["optimizer"]
    opt.load_state_dict(
        {
            "param_groups": original["param_groups"],
            "state": {
                i: {k: local(t, rank) if t.ndim else t for k, t in fields.items()}
                for i, fields in original["state"].items()
            },
        }
    )
    return actor, ref, master, opt


class YieldReplay(Exception):
    pass


def should_yield(root, device):
    # All ranks must take the same branch even if a file appears mid-collective.
    flag = torch.tensor(
        [int((root / "YIELD").exists() or (root / "PAUSE").exists())], device=device
    )
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def backward(actor, ref, work, total, mode, device, root):
    resident = mode == "resident"
    actor.zero_grad(set_to_none=True)
    actor.set_reshard_after_forward(not resident)
    losses = torch.zeros(2, device=device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    dist.barrier()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tic = time.perf_counter()
    for i, mb in enumerate(work):
        if i % 4 == 0 and should_yield(root, device):
            raise YieldReplay()
        dummy = mb is None
        if dummy:
            mb = [{"prompt": [10, 20], "response": [30], "logp": [-1.0], "adv": 0.0}]
        last = i + 1 == len(work)
        actor.set_requires_gradient_sync(mode == "eager" or last)
        actor.set_reshard_after_backward(not resident or last)
        actor.set_is_last_backward(last)
        ids, row, pos, y, old, adv = pack(mb, device)
        with torch.no_grad():
            base = logp(ref, ids, row, pos, y)
        with Plan(3072).apply(actor.net, mb):
            lp = actor(ids, row, pos, y)
            loss, kl = objective(lp, old, base, adv, total)
            if dummy:
                loss = lp.sum() * 0.0
                kl = loss
            # FSDP averages over DP. Recover the global token sum / total.
            (loss * dist.get_world_size()).backward()
        losses += torch.stack([loss.detach(), kl.detach()])
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - tic
    measure = torch.tensor(
        [
            elapsed,
            torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0,
        ],
        device=device,
    )
    dist.all_reduce(measure, op=dist.ReduceOp.MAX)
    dist.all_reduce(losses)
    return {
        "seconds": measure[0].item(),
        "peak_gib": measure[1].item(),
        "loss": losses[0].item(),
        "kl": losses[1].item(),
    }


def update(actor, master, opt, device):
    sq = torch.zeros((), device=device)
    for w, p in zip(master, actor.net.parameters(), strict=True):
        w.grad = p.grad.to_local().float()
        sq += w.grad.square().sum()
    dist.all_reduce(sq)
    norm = sq.sqrt()
    if not norm.isfinite():
        raise ValueError("nonfinite gradients")
    with torch.no_grad():
        for w in master:
            w.grad.mul_((1 / (norm + 1e-6)).clamp_max(1))
        opt.step()
        opt.zero_grad(set_to_none=True)
        for w, p in zip(master, actor.net.parameters(), strict=True):
            if opt.state[w]["step"].item() != 13:
                raise ValueError("optimizer step mismatch")
            p.to_local().copy_(w)
    return norm.item()


def benchmark(args, device, rank):
    turns, _ = credits(read_batch(args.src, 13), 4)
    total = sum(len(t["response"]) for t in turns)
    bins = distribute(turns, 3072)
    sizes = [sum(len(t["response"]) for mb in lane if mb for t in mb) for lane in bins]
    if sum(sizes) != total:
        raise ValueError("token count drift")
    actor, ref, master, opt = initialize(args.src, device, rank)
    work = bins[rank]
    base = torch.load(
        args.fixed / "grad13.pt", map_location="cpu", weights_only=True, mmap=True
    )
    print(rank, "ready", len(work), sizes, flush=True)
    backward(actor, ref, work[:1], total, "eager", device, args.out)
    log = args.out / "records.jsonl"
    results = (
        [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
    )
    for mode in ("eager", "defer", "resident"):
        if mode in {r["mode"] for r in results}:
            continue
        with collective_counts() as counts:
            report = backward(actor, ref, work, total, mode, device, args.out)
        report["collectives"] = dict(counts)
        sums = compare_grad(
            (
                (local(base[k], rank), p.grad.to_local())
                for k, p in actor.net.named_parameters()
            ),
            device,
        )
        dist.all_reduce(sums)
        report.update(errors(sums))
        report.update(mode=mode, rank_tokens=sizes, batches_per_rank=len(work))
        if report["cosine"] < 0.99 or report["relative_l2"] > 0.1:
            raise ValueError(f"gradient drift {report}")
        if mode == "resident":
            report["step13_norm"] = update(actor, master, opt, device)
        results.append(report)
        if rank == 0:
            print(report, flush=True)
            with (args.out / "records.jsonl").open("a") as f:
                print(json.dumps(report, allow_nan=False), file=f)
    dist.barrier()
    if rank == 0:
        (args.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("src", "fixed", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        if dist.get_world_size() != 2:
            raise ValueError("needs two local ranks")
        benchmark(args, device, rank)
    except YieldReplay:
        print(
            "paused frozen replay before optimizer, completed modes retained",
            flush=True,
        )
        (args.out / "YIELD").touch()
    finally:
        dist.destroy_process_group()

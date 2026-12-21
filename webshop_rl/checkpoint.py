"""Rolling optimizer checkpoints. The frozen reference is always the pinned base."""

import json
import os
import random
import shutil
import signal
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


class Pause(Exception):
    """An uncommitted batch will be sampled again after restart."""


class StopRequest:
    def __init__(self, dest):
        self.file = dest / "PAUSE"
        self.requested = False

    def request(self, *_):
        self.requested = True

    def install(self):
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, self.request)

    def check(self):
        if self.requested or self.file.exists():
            raise Pause


def snapshot(learner, meta, step, updates, mixed):
    # CPU copies must not alias subsequent optimizer mutations.
    state = learner.opt.state_dict()
    opt = {
        "param_groups": state["param_groups"],
        "state": {
            i: {
                k: v.detach().to("cpu", copy=True) if torch.is_tensor(v) else v
                for k, v in item.items()
            }
            for i, item in state["state"].items()
        },
    }
    numpy_state = np.random.get_state()
    return {
        "schema": 1,
        "config": json.loads(json.dumps(meta)),
        "step": step,
        "updates": updates,
        "mixed": mixed,
        "names": [n for n, _ in learner.actor.named_parameters()],
        "master": [p.detach().to("cpu", copy=True) for p in learner.master],
        "optimizer": opt,
        "python_rng": random.getstate(),
        "numpy_rng": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def write_snapshot(dest, data):
    tmp = dest / "latest.pt.tmp"
    with tmp.open("wb") as f:
        torch.save(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest / "latest.pt")
    print("committed training state", data["step"], flush=True)


class Checkpoints:
    def __init__(self, dest):
        self.dest = dest
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.last = -1

    def submit(self, learner, meta, step, updates, mixed):
        if step == self.last:
            return
        if self.job is not None:
            self.job.result()
        data = snapshot(learner, meta, step, updates, mixed)
        self.job = self.pool.submit(write_snapshot, self.dest, data)
        self.last = step

    def close(self):
        self.pool.shutdown()
        if self.job is not None:
            self.job.result()


def validate(old, new):
    previous = old["args"].get("arm")
    if previous and (
        new["args"].get("arm") != previous or old.get("plan") != new.get("plan")
    ):
        raise ValueError("cannot change the intervention during a continuation")
    for k in ("revision", "catalog", "versions"):
        if old[k] != new[k]:
            raise ValueError(f"checkpoint mismatch: {k}")
    for k in (
        "seed",
        "groups",
        "size",
        "max_tokens",
        "dev_limit",
        "lr",
        "budget",
        "eager",
        "every",
    ):
        if old["args"][k] != new["args"][k]:
            raise ValueError(f"checkpoint mismatch: {k}")


@torch.no_grad()
def restore(learner, data):
    if data["schema"] != 1 or data["names"] != [
        n for n, _ in learner.actor.named_parameters()
    ]:
        raise ValueError("checkpoint parameter mismatch")
    for p, w, x in zip(learner.params, learner.master, data["master"], strict=True):
        if w.shape != x.shape or w.dtype != x.dtype:
            raise ValueError("master tensor mismatch")
        w.copy_(x)
        p.copy_(w)
    learner.opt.load_state_dict(data["optimizer"])
    random.setstate(data["python_rng"])
    np.random.set_state(data["numpy_rng"])
    torch.set_rng_state(data["torch_rng"])
    if data["cuda_rng"] and torch.cuda.is_available():
        # The actor ran on the last visible GPU. vLLM seeds each request explicitly.
        states = data["cuda_rng"]
        if len(states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(states)
        else:
            torch.cuda.set_rng_state(states[-1], device=learner.device)


def resume(src, dest, learner, meta):
    data = torch.load(
        src / "latest.pt", map_location="cpu", weights_only=True, mmap=True
    )
    validate(data["config"], meta)
    step = data["step"]
    if not 0 <= step <= meta["args"]["steps"]:
        raise ValueError("target step precedes the checkpoint")
    curve = (src / "curve.jsonl").read_text().splitlines()[:step] if step else []
    if [json.loads(x)["step"] for x in curve] != list(range(1, step + 1)):
        raise ValueError("incomplete source curve")
    for path in src.glob("*_???.json"):
        if path.stem.split("_")[0] not in ("train", "dev"):
            continue
        if int(path.stem[-3:]) <= step:
            for f in (path, path.with_suffix(".jsonl")):
                shutil.copyfile(f, dest / f.name)
    (dest / "curve.jsonl").write_text("".join(x + "\n" for x in curve))
    restore(learner, data)
    return step, data["updates"], data["mixed"]

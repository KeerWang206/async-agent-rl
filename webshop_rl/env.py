import hashlib
import json
import os
import random
import subprocess
from collections import defaultdict
from pathlib import Path


class Shop:
    def __init__(self):
        self.proc = subprocess.Popen(
            [".venv-web/bin/python", "-u", "-m", "webshop_rl.env_server"],
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONHASHSEED": "0",
                "PYTHONPATH": ".",
            },
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.goals = self.call("catalog", [])
        self.digest = hashlib.sha256(
            json.dumps(self.goals, sort_keys=True).encode()
        ).hexdigest()
        split = json.loads(Path("data/proposed_asins.json").read_text())
        self.by_asin = defaultdict(list)
        for g in self.goals:
            self.by_asin[g["asin"]].append(g["idx"])
        assert sorted(self.by_asin) == sorted(
            a for names in split.values() for a in names
        ), "ASIN grouping changed"
        self.split = split
        self.eval_ids = {}
        for name in ("dev", "test"):
            rng = random.Random(2026)
            self.eval_ids[name] = [rng.choice(self.by_asin[a]) for a in split[name]]
            rng.shuffle(self.eval_ids[name])
        self.manifest = {
            "sha256": self.digest,
            "goals": len(self.goals),
            "counts": {
                k: sum(len(self.by_asin[a]) for a in v) for k, v in split.items()
            },
            "eval_ids": self.eval_ids,
        }

    def check(self):
        assert self.manifest == json.loads(Path("data/manifest.json").read_text()), (
            "catalog drift"
        )

    def train_ids(self, seed, n):
        rng = random.Random(seed)
        return [rng.choice(self.by_asin[a]) for a in rng.sample(self.split["train"], n)]

    def call(self, op, args):
        self.proc.stdin.write(json.dumps((op, args)) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"WebShop exited during {op}, see stderr")
        msg = json.loads(line)
        if "error" in msg:
            raise RuntimeError(msg["error"])
        return msg["ok"]

    def reset(self, ids):
        states = self.call("reset", ids)
        for i, s in zip(ids, states, strict=True):
            assert s["obs"].split(" [SEP] ")[2] == self.goals[i]["task"].strip()
        return states

    def step(self, pairs):
        return self.call("step", pairs)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.proc.stdin.close()
        self.proc.stdout.close()
        self.proc.wait(timeout=15)

"""Replay recorded actions out of order. Response IDs/logp are alignment sentinels."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .env import Shop
from .pipeline import collect_pipeline
from .policy import MODEL, project
from .rollout import collect


class ActionPlayer:
    def __init__(self, rows, tokenizer, seed):
        self.tokenizer = tokenizer
        self.lookup = {}
        self.live = {}
        self.llm_engine = self
        for r in rows:
            for j, t in enumerate(r["turns"]):
                key = seed + r["idx"] * 1000 + r["sample"] * 20 + j
                if key in self.lookup:
                    raise ValueError("ambiguous seed")
                self.lookup[key] = t

    def get_tokenizer(self):
        return self.tokenizer

    def _preprocess_cmpl_one(self, item):
        return item

    def _reply(self, name, item, params):
        key = params.seed
        t = self.lookup[key]
        prompt = item["prompt_token_ids"]
        if len(prompt) != t["context"]:
            raise ValueError(f"context length drift at {name}")
        header = "<think>x</think>" if t["valid"] else ""
        # Unique per-turn signal for testing request routing, not original model logits.
        token = key % 150000
        text = header + "<action>" + t["action"] + "</action>"
        # Invalid-format fallbacks can be raw 20-character suffixes. Wrapping
        # such a suffix in tags would strip whitespace from the recorded action.
        target = (t["action"], t["valid"])
        if project(text) != target:
            text = t["action"]
        if project(text) != target:
            raise ValueError("cannot reproduce projected action")
        output = SimpleNamespace(
            text=text,
            token_ids=[token] * t["generated"],
            finish_reason="length" if t["truncated"] else "stop",
            logprobs=[{token: SimpleNamespace(logprob=-key / 1e7)}] * t["generated"],
        )
        return SimpleNamespace(
            request_id=name, finished=True, prompt_token_ids=prompt, outputs=[output]
        )

    def generate(self, inputs, sampling_params, use_tqdm):
        return [
            self._reply(str(i), x, p)
            for i, (x, p) in enumerate(zip(inputs, sampling_params, strict=True))
        ]

    def add_request(self, name, item, params):
        if name in self.live:
            raise ValueError("duplicate request")
        self.live[name] = self._reply(name, item, params)

    def step(self):
        # Vary the completion order. A per-turn barrier would hide routing bugs.
        return [self.live.popitem()[1] for _ in range(min(3, len(self.live)))]

    def abort_request(self, keys):
        for k in keys:
            self.live.pop(k, None)

    def has_unfinished_requests(self):
        return bool(self.live)


def check(path, shop, tokenizer):
    from .learner import credits

    rows = [json.loads(s) for s in path.read_text().splitlines()]
    step = int(path.stem[-3:])
    seed = step * 1000000 + 37
    player = ActionPlayer(rows, tokenizer, seed)
    goals = [r["idx"] for r in rows[::4]]
    args = {"group_size": 4, "train": True, "seed": seed}
    a, _ = collect(player, shop, goals, **args)
    b, _ = collect_pipeline(player, shop, goals, **args)
    if a != b:
        raise ValueError("different episode, prompt, token or logprob alignment")
    credits(b, 4, 0.1)
    for r in b:
        for t in r["turns"]:
            for k in ("prompt", "response", "logp"):
                del t[k]
    if rows != b:
        raise ValueError("saved actions, labels or advantages differed")
    print(path, len(b), sum(len(r["turns"]) for r in b), "OK", flush=True)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    with Shop() as shop:
        shop.check()
        for log in parser.parse_args().logs:
            check(log, shop, tok)

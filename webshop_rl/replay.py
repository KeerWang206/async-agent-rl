"""Re-execute the saved actions without the LLM and audit task and reward identity."""

import argparse
import json
from pathlib import Path

from .env import Shop
from .policy import MAX_TURNS


def audit(shop, rows):
    ids = [r["idx"] for r in rows]
    states = shop.reset(ids)
    checked = 0
    for row, state in zip(rows, states, strict=True):
        if (
            state["obs"].split(" [SEP] ")[2] != row["task"]
            or shop.goals[row["idx"]]["asin"] != row["asin"]
        ):
            raise ValueError("misaligned task")
    for step in range(MAX_TURNS):
        commands = [
            (i, r["turns"][step]["action"])
            for i, r in enumerate(rows)
            if len(r["turns"]) > step
        ]
        if not commands:
            break
        for (i, _), state in zip(commands, shop.step(commands), strict=True):
            r = rows[i]
            assert state["executable"] == r["turns"][step]["executable"]
            last = step == len(r["turns"]) - 1
            if state["done"]:
                assert last and r["bought"]
                assert (
                    state["chosen"] == r["chosen"] and state["options"] == r["options"]
                )
                assert r["score"] == state["score"] and r["won"] == (
                    state["score"] == 1.0
                )
                checked += 1
            elif last:
                assert (
                    step == MAX_TURNS - 1
                    and not r["bought"]
                    and r["score"] == 0.0
                    and not r["won"]
                )
                checked += 1
    assert checked == len(rows)
    return checked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    args = p.parse_args()
    with Shop() as shop:
        shop.check()
        for path in args.paths:
            rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
            print(path, audit(shop, rows), "episodes OK", flush=True)


if __name__ == "__main__":
    main()

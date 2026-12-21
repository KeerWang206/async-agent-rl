"""Read-only run audit. Distinguish actual purchase variation from format-only signal."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def failure(r):
    if r["won"]:
        return "success"
    if not r["hit"]:
        return "no_target_shown"
    if not r["opened"]:
        return "shown_not_opened"
    if not r["bought"]:
        return "opened_timeout"
    if not r["exact"]:
        return "bought_another"
    if not r["options_ok"]:
        return "wrong_option"
    return "exact_but_low_reward"


def analyze(dest):
    cfg = json.loads((dest / "config.json").read_text())
    data = read(dest / "curve.jsonl")
    split = json.loads(Path("data/proposed_asins.json").read_text())
    train = set(split["train"])
    dev = set(split["dev"])
    bad = set(json.loads(Path("reports/options.json").read_text())["train"]["ids"])
    distinct = set()
    counts = Counter()
    for i, step in enumerate(data, 1):
        assert step["step"] == i
        rows = read(dest / f"train_{i:03d}.jsonl")
        members = defaultdict(list)
        for r in rows:
            assert r["asin"] in train and r["asin"] not in dev
            distinct.add(r["asin"])
            members[r["idx"]].append(r)
        assert len(members) == cfg["args"]["groups"]
        types = Counter()
        for idx, group in members.items():
            assert sorted(x["sample"] for x in group) == list(
                range(cfg["args"]["size"])
            )
            if idx in bad:
                counts["exact_option_undercount"] += 1
            if len({x["won"] for x in group}) == 2:
                types["mixed"] += 1
            elif len({t["valid"] for x in group for t in x["turns"]}) == 2:
                types["format_only"] += 1
            else:
                types["constant"] += 1
        assert types["mixed"] == step["mixed"]
        counts.update(types)
    evaluation = {}
    for path in sorted(dest.glob("dev_*.jsonl")):
        rows = read(path)
        assert all(r["asin"] in dev for r in rows)
        evaluation[path.stem] = dict(Counter(failure(r) for r in rows))
    seconds = sum(d["iteration_s"] for d in data)
    return {
        "steps": len(data),
        "distinct_train_asin": len(distinct),
        "groups": sum(d["groups"] for d in data),
        "training": dict(counts),
        "trajectories": sum(d["n"] for d in data),
        "turns": sum(d["turns"] for d in data),
        "wall_s": seconds,
        "times_s": {
            k: sum(d[k] for d in data)
            for k in ("seconds", "generate_s", "update_s", "publish_s")
        },
        "mean_abs_logp_error": mean(d["mae_logp"] for d in data if d["updated"]),
        "actor_peak_gib": max(d["peak_GiB"] for d in data if d["updated"]),
        "dev": evaluation,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    a = p.parse_args()
    result = analyze(a.run)
    print(json.dumps(result, indent=2))
    (a.run / "audit.json").write_text(json.dumps(result, indent=2) + "\n")

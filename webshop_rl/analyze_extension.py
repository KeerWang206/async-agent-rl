"""Pre-specified target-paired analysis, including order quality and signal counts."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .compare import load, paired
from .extension import PLAN, fingerprint
from .purchases import purchase_diagnostics
from .rollout import summarize


def training_stats(arm):
    curve = [
        json.loads(line)
        for line in (arm / "curve.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if [r["step"] for r in curve] != list(range(1, 25)):
        raise ValueError("expected 24 steps")
    extra = curve[12:]
    types = Counter()
    trajectories = []
    undercount = set(
        json.loads(Path("reports/options.json").read_text())["train"]["ids"]
    )
    overlap = 0
    for d in extra:
        members = defaultdict(list)
        for line in (arm / f"train_{d['step']:03d}.jsonl").read_text().splitlines():
            row = json.loads(line)
            members[row["idx"]].append(row)
            trajectories.append(row)
        for idx, group in members.items():
            if idx in undercount:
                overlap += 1
            if len({r["won"] for r in group}) == 2:
                types["mixed"] += 1
            elif len({t["valid"] for r in group for t in r["turns"]}) == 2:
                types["format_variation_only"] += 1
            else:
                types["constant"] += 1
    if len(trajectories) != 192 or types["mixed"] != sum(r["mixed"] for r in extra):
        raise ValueError("inconsistent group counts")
    return {
        **summarize(trajectories),
        "groups": dict(types),
        "target_undercount": overlap,
        "kl_only_steps": [d["step"] for d in extra if d["kl_only"]],
        "active_turns": sum(d["active"] for d in extra),
        "peak_actor_gib": max(r["peak_GiB"] for r in extra),
        "mean_abs_logp_error": mean(r["mae_logp"] for r in extra),
        "retries": sum(r["retried_backward"] for r in extra),
        "times_s": {
            k: sum(r[k] for r in extra)
            for k in ("seconds", "generate_s", "update_s", "publish_s", "iteration_s")
        },
    }


def compare_models(models, ids):
    contrasts = {}
    for first, second in (
        ("keep", "remove"),
        ("step12", "keep"),
        ("step12", "remove"),
        ("base", "step12"),
        ("base", "keep"),
        ("base", "remove"),
    ):
        pair = paired(models[first], models[second], ids)
        detail = purchase_diagnostics(models[first], models[second], ids)
        contrasts[f"{first}_to_{second}"] = {**pair, **detail}
    return contrasts


def analyze(root):
    if PLAN.read_bytes() != (root / "plan.json").read_bytes():
        raise ValueError("plan drift")
    plan = json.loads(PLAN.read_text())
    ids = plan["goals"]
    models = {}
    for name in ("base", "step12", "keep", "remove"):
        meta = json.loads((root / "confirm" / (name + ".json")).read_text())
        if (
            meta["catalog"],
            meta["plan"],
            meta["policy"],
            meta["temperature"],
            meta["seed"],
            meta["max_tokens"],
        ) != (plan["catalog"], fingerprint(), name, 0.4, 2026, 512):
            raise ValueError("mismatched configuration")
        models[name] = load(root / "confirm" / (name + ".jsonl"))
    dev_ids = json.loads(Path("data/manifest.json").read_text())["eval_ids"]["dev"]
    dev = {
        "base": load(Path(plan["base"]) / "dev_000.jsonl"),
        "step12": load(Path(plan["base"]) / "dev_012.jsonl"),
    }
    out = {
        "plan": fingerprint(),
        "training": {},
        "development": {},
        "comparison": compare_models(models, ids),
    }
    # Secondary sensitivity only. No target is removed from the primary analysis.
    known = set(json.loads(Path("reports/options.json").read_text())["train"]["ids"])
    clean = [i for i in ids if i not in known]
    out["sensitivity_excluded"] = sorted(known.intersection(ids))
    out["sensitivity"] = compare_models(
        {name: {i: rows[i] for i in clean} for name, rows in models.items()}, clean
    )
    for arm in ("keep", "remove"):
        out["training"][arm] = training_stats(root / arm)
        dev[arm] = load(root / arm / "dev_024.jsonl")
        mid = load(root / arm / "dev_018.jsonl")
        out["development"][arm + "_018"] = paired(dev["step12"], mid, dev_ids)
    out["development"].update(compare_models(dev, dev_ids))
    (root / "analysis.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for name, r in out["comparison"].items():
        print(
            name,
            r["before"]["wins"],
            r["after"]["wins"],
            len(r["improved"]),
            len(r["lost"]),
            r["p_mcnemar_two_sided"],
            r["paired"]["won"],
            flush=True,
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)

import json
from pathlib import Path

import pytest
import torch

from webshop_rl.checkpoint import validate
from webshop_rl.credit_audit import measure
from webshop_rl.extension import PLAN, key
from webshop_rl.learner import credits
from webshop_rl.profile_extension import profile_step


def test_format_ablation():
    group = [
        {
            "idx": 1,
            "task": "A",
            "sample": i,
            "won": False,
            "turns": [{"valid": bool(i)}],
        }
        for i in range(2)
    ]
    assert credits(group, 2, 0.1)[1]["active"] == 2
    assert credits(group, 2, 0.0)[1]["active"] == 0
    group[1]["won"] = True
    turns, stats = credits(group, 2, 0.0)
    assert stats["mixed"] == 1
    torch.testing.assert_close(
        torch.tensor([t["adv"] for t in turns]), torch.tensor([-(2**-0.5), 2**-0.5])
    )


def test_freeze():
    labels = json.loads(Path("data/items_ins_v2_1000.json").read_text())
    split = json.loads(Path("data/proposed_asins.json").read_text())
    plan = json.loads(PLAN.read_text())
    blocked = set(plan["blocked_asins"])
    assert len(set(plan["goals"])) == 128
    assert len({key(a, labels) for a in blocked}) == 128
    assert blocked.issubset(split["train"])
    assert set(plan["goals"]).isdisjoint(
        i for ids in plan["training"].values() for i in ids
    )
    assert {key(a, labels) for a in blocked}.isdisjoint(
        key(a, labels) for a in split["dev"] + split["test"]
    )


def test_no_silent_arm_switch():
    data = {"args": {"arm": "remove"}, "plan": "abc"}
    with pytest.raises(ValueError, match="intervention"):
        validate(data, {"args": {"arm": "keep"}, "plan": "abc"})


def test_credit_replay_separates_format_from_outcome():
    rows = [
        {
            "idx": 1,
            "task": "A",
            "sample": i,
            "won": False,
            "turns": [{"valid": bool(i), "generated": i + 1}],
        }
        for i in range(4)
    ]
    result = measure(rows)
    assert result["keep"]["active_tokens"] == 10
    assert result["keep"]["format_only_absolute_advantage_sum"] > 0
    assert result["remove"]["active_tokens"] == 0
    rows[-1]["won"] = True
    result = measure(rows)
    for counts in result.values():
        assert counts["active_tokens"] == 10
        assert counts["mixed_absolute_advantage_sum"] > 0
        assert counts["format_only_absolute_advantage_sum"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        measure(rows[:-1])


def test_profile_reconstructs_padded_inputs_and_timers():
    episodes = [
        {"turns": [{"context": n, "generated": 2, "adv": float(n == 4)}]}
        for n in (4, 3)
    ]
    row = {
        "step": 13,
        "n": 2,
        "turns": 2,
        "generated": 4,
        "retried_backward": False,
        "minibatches": 1,
        "iteration_s": 10,
        "seconds": 5,
        "generate_s": 4,
        "update_s": 3,
        "publish_s": 1,
    }
    result = profile_step(row, episodes, 10)
    assert result["padded_input_tokens"] == 10
    assert result["forward_input_tokens"] == 9
    assert result["zero_adv_tokens"] == 2
    assert sum(result["seconds"].values()) == 10
    with pytest.raises(ValueError, match="schedule"):
        profile_step(row, episodes, 9)

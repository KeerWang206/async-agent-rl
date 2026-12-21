import json
from pathlib import Path

import pytest

from webshop_rl.compare import paired
from webshop_rl.shop_outcomes import breakdown


def test_split():
    split = json.loads(Path("data/proposed_asins.json").read_text())
    labels = json.loads(Path("data/items_ins_v2_1000.json").read_text())
    sets = []
    for k in ["train", "dev", "test"]:
        ids = split[k]
        assert len(set(ids)) == len(ids)
        goals = {" ".join(labels[i]["instruction"].casefold().split()) for i in ids}
        assert all(goals.isdisjoint(prev) for prev in sets)
        sets.append(goals)
    assert sum(len(v) for v in split.values()) == 415


def test_paired():
    base = {
        i: {
            "idx": i,
            "asin": str(i),
            "task": str(i),
            "won": False,
            "score": 0.0,
            "bought": False,
            "hit": False,
            "opened": False,
            "exact": False,
            "options_ok": False,
            "turns": [
                {
                    "valid": True,
                    "executable": True,
                    "truncated": False,
                    "short_history": False,
                    "generated": 1,
                }
            ],
        }
        for i in range(6)
    }
    final = {i: {**r, "won": True, "score": 1.0} for i, r in base.items()}
    assert paired(base, final, list(base))["p_mcnemar_two_sided"] == pytest.approx(
        0.03125
    )
    assert paired(base, base, list(base))["p_mcnemar_two_sided"] == 1.0
    with pytest.raises(ValueError):
        paired(base, final, [1, 2])


def test_orders_are_independent_of_environment_wins():
    goals = [{"asin": "a", "task": "shirt", "options": {"color": "blue"}}]
    row = {
        "idx": 0,
        "asin": "a",
        "task": "shirt",
        "bought": True,
        "chosen": "a",
        "options": {"color": "red"},
        "won": True,
        "exact": True,
        "options_ok": False,
    }
    result = breakdown([row], goals)
    assert result["wrong_options"] == result["full_score_without_exact_match"] == 1
    assert result["correct"] == 0
    with pytest.raises(ValueError, match="purchase label"):
        breakdown([{**row, "options_ok": True}], goals)

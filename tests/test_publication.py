from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from webshop_rl.bench_online import summarize
from webshop_rl.learner import Learner
from webshop_rl.publication import SharedActor


def test_shared_actor_layout_and_exclusion(tmp_path):
    actor = torch.nn.Linear(3, 5, dtype=torch.bfloat16)
    with SharedActor(tmp_path) as slot:
        with slot.stage(actor) as first:
            old = {k: v.clone() for k, v in load_file(first).items()}
            with (
                pytest.raises(RuntimeError, match="still in progress"),
                slot.stage(actor),
            ):
                pass
        with torch.no_grad():
            for p in actor.parameters():
                p.add_(1)
        with slot.stage(actor) as second:
            assert first == second
            values = load_file(second)
            for k, p in actor.named_parameters():
                assert torch.equal(values[k], p)
                assert not torch.equal(values[k], old[k])
        with (
            pytest.raises(ValueError, match="layout"),
            slot.stage(torch.nn.Linear(3, 4, dtype=torch.bfloat16)),
        ):
            pass
    assert not Path(first).exists()


def test_failed_refresh_cannot_reuse_slot(tmp_path):
    learner = SimpleNamespace(actor=torch.nn.Linear(2, 2, dtype=torch.bfloat16))
    llm = SimpleNamespace(
        collective_rpc=lambda method, args: [2], reset_prefix_cache=lambda: False
    )
    with SharedActor(tmp_path) as slot:
        with pytest.raises(RuntimeError, match="cache reset"):
            Learner.publish(learner, llm, slot)
        with pytest.raises(RuntimeError, match="failed"):
            Learner.publish(learner, llm, slot)


def test_counterfactual_counts_shared_work_once():
    cases = [
        {
            "first": name,
            "common_s": 9.0,
            "fresh_s": 3.0,
            "reuse_s": 1.0,
            "observed_iteration_s": actual,
        }
        for name, actual in [("fresh", 12), ("reuse", 10)]
    ]
    out = summarize(cases)
    assert out["estimated_step_time_reduction"] == pytest.approx(2 / 12)
    assert out["observed_first_delivery_iterations"] == {"fresh": [12], "reuse": [10]}

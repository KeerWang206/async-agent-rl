from types import SimpleNamespace

import pytest

from webshop_rl import pipeline, rollout
from webshop_rl.check_pipeline import ActionPlayer
from webshop_rl.crossover import optimized


class Sim:
    def __init__(self):
        self.goals = {42: {"asin": "product"}}

    def reset(self, ids):
        self.depth = [0] * len(ids)
        return [{"obs": "a [SEP] b [SEP] buy"} for _ in ids]

    def step(self, commands):
        states = []
        for i, act in commands:
            self.depth[i] += 1
            done = self.depth[i] == i + 1 and i != 3
            states.append(
                {
                    "obs": str(self.depth[i]),
                    "done": done,
                    "score": float(done),
                    "target_opened": True,
                    "hit": True,
                    "matched_options": True,
                    "executable": True,
                    "chosen": "product",
                    "options": {},
                }
            )
        return states


@pytest.fixture
def fixture_player(monkeypatch):
    turns = [
        {
            "context": 2,
            "valid": True,
            "action": f"click[{n}]",
            "generated": n + 1,
            "truncated": False,
        }
        for n in range(15)
    ]
    rows = [{"idx": 42, "sample": i, "turns": turns} for i in range(4)]

    def encode(tok, task, state, history):
        return state["obs"], [5, len(history) + 1], False

    monkeypatch.setattr(rollout, "encode", encode)
    monkeypatch.setattr(pipeline, "encode", encode)
    return ActionPlayer(rows, None, 2026)


def test_reverse_order_matches_barrier_and_timeout(fixture_player):
    player = fixture_player
    args = (player, Sim(), [42], 4, True)
    a, _ = rollout.collect(*args)
    b, timing = pipeline.collect_pipeline(*args)
    assert a == b
    assert [len(e["turns"]) for e in b] == [1, 2, 3, 15]
    assert [e["bought"] for e in b] == [True, True, True, False]
    assert not player.live
    assert timing["rejoined_while_decoding"] > 0
    assert b[1]["turns"][1]["response"] == [44047] * 2


def test_pipeline_cancel_and_foreign_output(fixture_player):
    player = fixture_player

    def cancel():
        raise InterruptedError()

    with pytest.raises(InterruptedError):
        pipeline.collect_pipeline(player, Sim(), [42], 4, True, check_stop=cancel)
    assert not player.live
    player.step = lambda: [SimpleNamespace(finished=True, request_id="wrong")]
    with pytest.raises(RuntimeError, match="foreign"):
        pipeline.collect_pipeline(player, Sim(), [42], 4, True)
    assert not player.live


def test_crossover_balances_gpu_and_order():
    for steps in (4, 8, 12):
        for i in range(steps):
            assert optimized(0, i) != optimized(1, i)
        for side in (0, 1):
            assert sum(optimized(side, i) for i in range(steps)) == steps // 2


def test_invalid_projected_suffix_keeps_its_whitespace():
    action = "\n'click[b09s3bn15c]'"
    turn = {
        "context": 1,
        "valid": False,
        "generated": 3,
        "action": action,
        "truncated": False,
    }
    player = ActionPlayer([{"idx": 1, "sample": 0, "turns": [turn]}], None, 0)
    out = player.generate(
        [{"prompt_token_ids": [1]}], [SimpleNamespace(seed=1000)], False
    )
    assert rollout.project(out[0].outputs[0].text) == (action, False)


def test_occupied_engine_rejected(fixture_player):
    player = fixture_player
    player.live["other"] = "reserved"
    with pytest.raises(RuntimeError, match="exclusive ownership"):
        pipeline.collect_pipeline(player, Sim(), [42], 4, True)
    assert player.live == {"other": "reserved"}

import pytest
import torch

from webshop_rl.learner import credits, logp, objective, pack
from webshop_rl.policy import project, prompt


def episode(i, win, n=2):
    return {
        "idx": 10,
        "sample": i,
        "task": "abc",
        "won": win,
        "turns": [{"valid": True} for _ in range(n)],
    }


def test_same_task_per_group():
    with pytest.raises(ValueError):
        credits([episode(0, True)], 2)
    with pytest.raises(ValueError):
        credits([episode(0, True), episode(0, False)], 2)


def test_cross_step_advantages():
    ts, s = credits([episode(0, True, 1), episode(1, False, 2)], 2)
    assert s["mixed"] == 1
    y = torch.tensor([10.0, 0.0, 0.0])
    torch.testing.assert_close(
        torch.tensor([t["adv"] for t in ts]), (y - y.mean()) / (y.std() + 1.0e-6)
    )
    ts, s = credits([episode(0, False), episode(1, False)], 2)
    assert s["mixed"] == s["active"] == 0
    bad = episode(0, False)
    bad["turns"][1]["valid"] = False
    _, s = credits([bad, episode(1, False)], 2)
    assert s["mixed"] == 0 and s["active"] == 4  # report format signal separately


def test_causal_indices():
    ts = [
        {"prompt": [1, 2, 3, 4], "response": [5, 6], "logp": [-1.0, -0.2], "adv": 1.0},
        {"prompt": [7], "response": [8], "logp": [-0.1], "adv": -1.0},
    ]
    ids, row, pos, y, _old, adv = pack(ts, "cpu")
    assert ids[row, pos].tolist() == [4, 5, 7]
    assert y.tolist() == [5, 6, 8]
    assert adv.tolist() == [1.0, 1.0, -1.0]


def test_causal_padding():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(7)
    config = Qwen2Config(
        vocab_size=151646,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
    )
    model = Qwen2ForCausalLM(config).eval()
    ts = [
        {"prompt": [1, 2, 3, 4], "response": [5, 6], "logp": [-1.0, -0.2], "adv": 1.0},
        {"prompt": [7], "response": [8], "logp": [-0.1], "adv": -1.0},
    ]
    full = logp(model, *pack(ts, "cpu")[:4])
    singles = torch.cat([logp(model, *pack([t], "cpu")[:4]) for t in ts])
    torch.testing.assert_close(full, singles)


def test_microbatch_equivalence():
    x = torch.tensor([-1.0, -1.5, -0.9, -0.3, -1.7], requires_grad=True)
    ref = x.detach() + 0.1
    old = x.detach() + 0.05
    adv = torch.tensor([1.0, -1.0, 0.0, -1.0, 0.0])

    def reduce(s):
        return objective(x[s], old[s], ref[s], adv[s], len(x))[0]

    whole = reduce(slice(None))
    split = reduce(slice(1)) + reduce(slice(1, 3)) + reduce(slice(3, None))
    torch.testing.assert_close(whole, split)
    torch.testing.assert_close(
        torch.autograd.grad(whole, x)[0], torch.autograd.grad(split, x)[0]
    )


def test_parser_history():
    a, valid = project("<think>x</think><action>click[BUY NOW]</action>")
    assert valid and a == "click[buy now]"
    assert project("<action>click[BUY NOW]</action>") == ("click[buy now]", False)
    p = prompt(
        "task",
        "obs",
        {"has_search_bar": False, "clickables": ["buy now"]},
        [("secret", "a"), ("b", "c"), ("c", "d")],
    )
    assert "secret" not in p and "Observation 2:" in p and "click[buy now]" in p

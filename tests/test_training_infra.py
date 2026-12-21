from types import SimpleNamespace

import pytest
import torch

from webshop_rl.crossover import optimized
from webshop_rl.learner import batches, objective
from webshop_rl.planner import Plan
from webshop_rl.sharded import distribute
from webshop_rl.shared_run import foreign


def test_activation_plan_preserves_layout_and_resets_on_error():
    p = Plan(tokens=3072, activation_gib=8)
    layers = [SimpleNamespace(gradient_checkpointing=True) for _ in range(28)]
    net = SimpleNamespace(model=SimpleNamespace(layers=layers))
    small = p.checkpointed(500, 64, 28)
    large = p.checkpointed(3072, 768, 28)
    assert 0 <= small < large <= 28
    assert p.checkpointed(3072, 64, 28) <= large
    with (
        pytest.raises(RuntimeError),
        p.apply(net, [{"prompt": [1] * 100, "response": [1]}]),
    ):
        assert not any(x.gradient_checkpointing for x in layers)
        raise RuntimeError("aborted")
    assert all(x.gradient_checkpointing for x in layers)


def test_distributed_layout_and_loss_scaling():
    turns = [
        {"prompt": [8] * n, "response": [2] * m} for n, m in [(10, 1), (7, 2), (4, 3)]
    ]
    bins = distribute(turns, 10)
    assert len(bins[0]) == len(bins[1]) == 2
    assert sum(mb is None for lane in bins for mb in lane) == 1
    assert sorted(id(t) for lane in bins for mb in lane if mb for t in mb) == sorted(
        map(id, turns)
    )
    assert len(list(batches(turns, 10))) == 3
    # Unequal numbers of response tokens, including a zero-advantage KL term.
    w = torch.tensor(0.21, requires_grad=True)
    old = torch.tensor([-1.0, -1.5, -1.9, -1.2, -1.4, -1.1])
    adv = torch.tensor([1.0, 0.0, -0.5, 0.1, 0.0, 1.0])
    scale = torch.arange(1.0, 7.0) / 12

    def loss(s):
        return objective(old[s] + w * scale[s], old[s], old[s] - 0.05, adv[s], 6)[0]

    expected = torch.autograd.grad(loss(slice(None)), w)[0]
    actual = (
        sum(torch.autograd.grad(2 * loss(s), w)[0] for s in [slice(0, 1), slice(1, 6)])
        / 2
    )
    torch.testing.assert_close(actual, expected)


def test_stack_is_two_independent_continuations():
    for i in range(12):
        assert not optimized(0, i, "stack")
        assert optimized(1, i, "stack")


def test_only_descendant_processes_are_ours():
    launcher = SimpleNamespace(
        pid=11,
        children=lambda recursive: [SimpleNamespace(pid=15), SimpleNamespace(pid=16)],
    )
    assert foreign({11, 15, 16}, launcher) == set()
    assert foreign({15, 42}, launcher) == {42}

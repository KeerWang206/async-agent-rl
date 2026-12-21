from unittest.mock import Mock

import torch

from webshop_rl.learner import Learner


def test_partial_gradients_are_discarded(monkeypatch):
    learner = Learner.__new__(Learner)
    learner.device = "cpu"
    actor = torch.nn.Linear(1, 1, bias=False)
    learner.actor = actor
    actor.gradient_checkpointing_enable = Mock()
    actor.gradient_checkpointing_disable = Mock()
    learner.params = list(actor.parameters())
    learner.master = [p.detach().clone().requires_grad_() for p in learner.params]
    learner.opt = torch.optim.AdamW(learner.master, lr=1.0e-6)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    seen = []

    def simulate(turns, total, budget, check_stop):
        seen.append((len(turns), total, budget))
        if len(seen) == 1:
            actor.weight.grad = torch.full_like(actor.weight, 7.0)
            raise torch.cuda.OutOfMemoryError("simulated")
        assert actor.weight.grad is None
        actor.weight.grad = torch.full_like(actor.weight, 0.25)
        return [0.0, 0.0, 0.0, 0.0], 2

    learner._backward = simulate
    rows = [
        {
            "idx": 3,
            "sample": i,
            "task": "buy",
            "won": bool(i),
            "turns": [{"valid": True, "response": [1, 2, 3]}],
        }
        for i in range(2)
    ]
    report = learner.run(rows, 2, 3072)
    assert seen == [(2, 6, 3072), (2, 6, 2048)]
    assert report["retried_backward"] and report["grad_norm"] == 0.25
    assert learner.opt.state[learner.master[0]]["step"] == 1
    actor.gradient_checkpointing_enable.assert_called_once()
    actor.gradient_checkpointing_disable.assert_called_once()

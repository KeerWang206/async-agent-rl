import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from webshop_rl.checkpoint import Checkpoints, Pause, StopRequest, resume


def mini_learner():
    actor = torch.nn.Linear(9, 3, dtype=torch.bfloat16)
    params = list(actor.parameters())
    master = [x.detach().float().requires_grad_(True) for x in params]
    return SimpleNamespace(
        actor=actor,
        params=params,
        master=master,
        opt=torch.optim.AdamW(master, lr=1e-3),
    )


def advance(m):
    for p in m.master:
        p.grad = torch.randn_like(p) * random.random() + float(np.random.normal())
    m.opt.step()
    m.opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        for p, w in zip(m.params, m.master, strict=True):
            p.copy_(w)


def test_resume_matches_next_step(tmp_path):
    cfg = {
        "revision": "base",
        "catalog": "1",
        "versions": {"torch": torch.__version__},
        "args": {
            "seed": 37,
            "groups": 4,
            "size": 4,
            "max_tokens": 512,
            "dev_limit": None,
            "lr": 1e-3,
            "budget": 4096,
            "eager": False,
            "every": 6,
            "steps": 12,
        },
    }
    orig = mini_learner()
    advance(orig)
    (tmp_path / "curve.jsonl").write_text('{"step":1}\n{"step":2}\n')
    for i in (1, 2):
        for ext in ("jsonl", "json"):
            (tmp_path / f"train_{i:03d}.{ext}").write_text("{}\n")
    cp = Checkpoints(tmp_path)
    cp.submit(orig, cfg, 1, 1, 3)
    advance(orig)
    cp.close()
    fresh = mini_learner()
    dest = tmp_path / "new"
    dest.mkdir()
    assert resume(tmp_path, dest, fresh, cfg) == (1, 1, 3)
    assert json.loads((dest / "curve.jsonl").read_text())["step"] == 1
    assert not (dest / "train_002.json").exists()
    advance(fresh)
    for p, q in zip(orig.master, fresh.master, strict=True):
        assert torch.equal(p, q)
        assert torch.equal(orig.opt.state[p]["exp_avg"], fresh.opt.state[q]["exp_avg"])
        assert torch.equal(
            orig.opt.state[p]["exp_avg_sq"], fresh.opt.state[q]["exp_avg_sq"]
        )
    for p, q in zip(orig.params, fresh.params, strict=True):
        assert torch.equal(p, q)
    with pytest.raises(ValueError, match="catalog"):
        resume(tmp_path, dest, fresh, {**cfg, "catalog": "mismatch"})


def test_stop(tmp_path):
    stop = StopRequest(tmp_path)
    stop.check()
    (tmp_path / "PAUSE").touch()
    with pytest.raises(Pause):
        stop.check()

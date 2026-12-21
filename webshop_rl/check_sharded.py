"""Two CPU ranks check real FSDP2 with an odd number of uneven microbatches."""

import copy
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from transformers import Qwen2Config, Qwen2ForCausalLM

from .learner import logp, objective, pack
from .sharded import Actor, YieldReplay, backward, collective_counts, distribute, local


def check():
    torch.manual_seed(42)
    rank = dist.get_rank()
    device = torch.device("cpu")
    cfg = Qwen2Config(
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=96,
        tie_word_embeddings=True,
    )
    net = Qwen2ForCausalLM(cfg)
    ref = copy.deepcopy(net).eval().requires_grad_(False)
    actor = Actor(copy.deepcopy(net)).train()
    actor.net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    mesh = init_device_mesh("cpu", (2,))
    for layer in actor.net.model.layers:
        fully_shard(layer, mesh=mesh, reshard_after_forward=True)
    fully_shard(actor, mesh=mesh, reshard_after_forward=True)
    turns = [
        {
            "prompt": [2, 4, 6, 9],
            "response": [t] * t,
            "adv": 0.5 if t % 2 else -0.8,
            "logp": [-4.6] * t,
        }
        for t in range(1, 6)
    ]
    total = 15
    work = distribute(turns, 8)[rank]
    target = 0.0
    for t in turns:
        ids, rows, pos, y, old, adv = pack([t], device)
        lp = logp(net, ids, rows, pos, y)
        loss, _ = objective(lp, old, logp(ref, ids, rows, pos, y), adv, total)
        target += loss.item()
        loss.backward()
    baseline = dict(net.named_parameters())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if not rank:
            (root / "YIELD").touch()
        try:
            backward(actor, ref, work, total, "eager", device, root)
        except YieldReplay:
            if not rank:
                (root / "YIELD").unlink()
        else:
            raise AssertionError("both ranks must stop")
        for mode in ("eager", "defer", "resident"):
            with collective_counts() as counts:
                result = backward(actor, ref, work, total, mode, device, root)
            assert abs(result["loss"] - target) < 1e-6
            for name, p in actor.net.named_parameters():
                torch.testing.assert_close(
                    p.grad.to_local(),
                    local(baseline[name].grad, rank),
                    rtol=1e-4,
                    atol=1e-6,
                )
            print(rank, mode, counts, "gradient OK", flush=True)


if __name__ == "__main__":
    dist.init_process_group("gloo")
    try:
        check()
    finally:
        dist.destroy_process_group()

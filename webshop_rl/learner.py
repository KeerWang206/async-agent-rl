"""One on-policy GRPO step. No context, observation, or pad token is a target."""

import tempfile
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from verl.trainer.ppo import core_algos as alg

from .planner import Plan


def credits(rows, size, format_penalty=0.1):
    # Upstream uses compute_mean_std_cross_steps=True. Each step receives
    # episode reward plus its own invalid-format penalty.
    groups = defaultdict(list)
    for r in rows:
        groups[r["idx"]].append(r)
    if size < 2 or not rows:
        raise ValueError("need at least two samples per goal")
    for members in groups.values():
        if (
            len(members) != size
            or {m["sample"] for m in members} != set(range(size))
            or len({m["task"] for m in members}) != 1
            or any(not m["turns"] for m in members)
        ):
            raise ValueError("incomplete or mismatched group")
    keys, rewards, turns = [], [], []
    for r in rows:
        for t in r["turns"]:
            keys.append(r["idx"])
            rewards.append(10.0 * r["won"] - format_penalty * (not t["valid"]))
            turns.append(t)
    scores = torch.tensor(rewards, dtype=torch.float32).view(-1, 1)
    a, _ = alg.compute_grpo_outcome_advantage(
        scores, torch.ones_like(scores), np.array(keys)
    )
    for turn, val in zip(turns, a[:, 0].tolist(), strict=True):
        turn["adv"] = val
    mixed = sum(len({m["won"] for m in ms}) > 1 for ms in groups.values())
    return turns, {
        "groups": len(groups),
        "mixed": mixed,
        "active": sum(bool(t["adv"]) for t in turns),
    }


def batches(turns, budget):
    # Right padding can never affect an earlier causal target.
    buf = []
    max_len, responses = 0, 0

    def length(t):
        return len(t["prompt"]) + len(t["response"]) - 1

    for t in sorted(turns, key=length, reverse=True):
        n = len(t["response"])
        if buf and (
            (len(buf) + 1) * max_len > budget or responses + n > 768 or len(buf) >= 8
        ):
            yield buf
            buf = []
            max_len, responses = 0, 0
        max_len = max(max_len, length(t))
        responses += n
        buf.append(t)
    if buf:
        yield buf


def pack(mb, device):
    texts, prev, row, y, old, adv = [], [], [], [], [], []
    for i, t in enumerate(mb):
        p, r = t["prompt"], t["response"]
        if not p or not r or len(r) != len(t["logp"]):
            raise ValueError("invalid token alignment")
        texts.append(p + r[:-1])
        prev.extend(range(len(p) - 1, len(p) + len(r) - 1))
        row.extend([i] * len(r))
        y.extend(r)
        old.extend(t["logp"])
        adv.extend([t["adv"]] * len(r))
    maxlen = max(map(len, texts))
    ids = [v + [151643] * (maxlen - len(v)) for v in texts]
    return tuple(torch.tensor(x, device=device) for x in (ids, row, prev, y, old, adv))


def logp(model, ids, row, prev, y):
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state
    logits = model.lm_head(h[row, prev])
    return -torch.nn.functional.cross_entropy(logits.float(), y, reduction="none")


def objective(lp, old, ref, adv, total):
    mask = torch.ones_like(lp)[None, :]
    cfg = OmegaConf.create(
        {
            "clip_ratio": 0.2,
            "clip_ratio_low": None,
            "clip_ratio_high": None,
            "clip_ratio_c": 3.0,
            "global_batch_info": {"batch_num_tokens": total},
        }
    )
    pg, _ = alg.compute_policy_loss_vanilla(
        old[None, :],
        lp[None, :],
        adv[None, :],
        mask,
        config=cfg,
        metrics_as_tensors=True,
    )
    kl = alg.kl_penalty(lp, ref, "low_var_kl").sum() / total
    return pg + 0.01 * kl, kl


class Learner:
    def __init__(self, model, lr, device="cuda:1"):
        from transformers import AutoModelForCausalLM

        self.device = device
        self.model_path = model

        def build():
            m = AutoModelForCausalLM.from_pretrained(
                model,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).to(device)
            m.config.use_cache = False
            return m

        self.actor = build().train()
        self.ref = build().eval().requires_grad_(False)
        self.params = list(self.actor.parameters())
        self.master = [p.detach().float().requires_grad_(True) for p in self.params]
        self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=0.01, fused=True)

    def _backward(self, turns, total, budget, check_stop):
        self.actor.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(self.device)
        sums = torch.zeros(4, device=self.device)
        plan = budget if isinstance(budget, Plan) else None
        for j, mb in enumerate(batches(turns, plan.tokens if plan else budget)):
            if check_stop is not None:
                check_stop()
            ids, row, prev, y, old, adv = pack(mb, self.device)
            with torch.no_grad():
                ref = logp(self.ref, ids, row, prev, y)
            with plan.apply(self.actor, mb) if plan else nullcontext():
                lp = logp(self.actor, ids, row, prev, y)
                loss, kl = objective(lp, old, ref, adv, total)
                loss.backward()
            with torch.no_grad():
                d = lp - old
                sums += torch.stack(
                    [
                        loss,
                        kl,
                        d.abs().sum() / total,
                        ((d.exp() - 1).abs() > 0.2).sum() / total,
                    ]
                )
            del lp, loss, kl, ref
        return sums.tolist(), j + 1

    def run(
        self,
        rows,
        size,
        budget=4096,
        check_stop=None,
        *,
        format_penalty=0.1,
        always_step=False,
    ):
        turns, stats = credits(rows, size, format_penalty)
        total = sum(len(t["response"]) for t in turns)
        if stats["active"] == 0 and not always_step:
            return {**stats, "updated": False}
        retry = False
        try:
            values, count = self._backward(turns, total, budget, check_stop)
        except torch.cuda.OutOfMemoryError:
            # Only the pre-optimizer phase is safe to retry. Leave the except
            # scope before releasing cached blocks so traceback tensors can die.
            retry = True
        if retry:
            print("replaying full backward with activation checkpointing", flush=True)
            self.actor.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            already_checkpointing = getattr(
                self.actor, "is_gradient_checkpointing", False
            )
            self.actor.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            try:
                values, count = self._backward(
                    turns,
                    total,
                    min(2048, budget.tokens if isinstance(budget, Plan) else budget),
                    check_stop,
                )
            except torch.cuda.OutOfMemoryError:
                if check_stop is None:
                    raise
                from .checkpoint import Pause

                print(
                    "backward exhausted memory twice, preserving previous step",
                    flush=True,
                )
                self.actor.zero_grad(set_to_none=True)
                raise Pause from None
            finally:
                if not already_checkpointing:
                    self.actor.gradient_checkpointing_disable()
        loss, kl, gap, clipped = values
        if not np.isfinite([loss, kl, gap, clipped]).all() or gap > 0.25:
            raise ValueError(f"Unstable policy: {values}")
        for p, w in zip(self.params, self.master, strict=True):
            if p.grad is None:
                raise RuntimeError("disconnected actor parameter")
            w.grad = p.grad.float()
            p.grad = None
        norm = torch.nn.utils.clip_grad_norm_(self.master, 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, w in zip(self.params, self.master, strict=True):
                p.copy_(w)
        torch.cuda.synchronize(self.device)
        return {
            **stats,
            "updated": True,
            "kl_only": stats["active"] == 0,
            "format_penalty": format_penalty,
            "loss": loss,
            "kl": kl,
            "mae_logp": gap,
            "clip_rate": clipped,
            "minibatches": count,
            "checkpointed_layers": budget.trace
            if isinstance(budget, Plan) and not retry
            else None,
            "retried_backward": retry,
            "grad_norm": norm.item(),
            "peak_GiB": torch.cuda.max_memory_allocated(self.device) / 2**30,
        }

    def publish(self, llm, slot=None):
        from safetensors.torch import save_file

        def refresh(path):
            (count,) = llm.collective_rpc("webshop_load_actor", args=(path,))
            if not count or not llm.reset_prefix_cache():
                raise RuntimeError("weight synchronization/cache reset failed")
            return count

        if slot is not None:
            with slot.stage(self.actor) as path:
                return refresh(path)
        with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
            path = str(Path(tmp, "actor.safetensors"))
            save_file(
                {k: v.detach().cpu() for k, v in self.actor.named_parameters()}, path
            )
            return refresh(path)

    def save(self, path):
        from .export import copy_tokenizer

        self.actor.save_pretrained(path)
        copy_tokenizer(self.model_path, path)

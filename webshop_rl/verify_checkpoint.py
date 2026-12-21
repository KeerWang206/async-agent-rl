"""Offline integrity checks after full-parameter training."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from .policy import MODEL


def verify(checkpoint):
    orig = Path(MODEL)
    first = AutoTokenizer.from_pretrained(orig, local_files_only=True)
    second = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    assert first.chat_template == second.chat_template
    assert first.get_vocab() == second.get_vocab()
    assert first.all_special_ids == second.all_special_ids
    with (
        safe_open(str(orig / "model.safetensors"), framework="pt") as a,
        safe_open(str(checkpoint / "model.safetensors"), framework="pt") as b,
    ):
        assert set(a.keys()) == set(b.keys())
        changed = total = edits = 0
        for k in sorted(a.keys()):
            x = a.get_tensor(k)
            y = b.get_tensor(k)
            assert x.shape == y.shape and x.dtype == y.dtype == torch.bfloat16
            modified = 0
            for left, right in zip(
                x.view(-1).split(2**20), y.view(-1).split(2**20), strict=True
            ):
                assert torch.isfinite(right).all(), k
                modified += (left != right).sum().item()
            total += x.numel()
            edits += modified
            changed += int(modified > 0)
        assert changed > 0
        return {
            "tensors": len(a.keys()),
            "changed": changed,
            "finite": True,
            "parameters": total,
            "changed_values": edits,
            "tokenizer": second.__class__.__name__,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    d = p.parse_args().checkpoint
    report = verify(d)
    (d.parent / (d.name + "_verification.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report)

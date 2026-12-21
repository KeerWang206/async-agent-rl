"""Keep the same Qwen tokenizer in exported checkpoints, without vLLM's cached subclass."""

import argparse
import json
import shutil
from pathlib import Path

from .policy import MODEL


def copy_tokenizer(model, checkpoint):
    from transformers import AutoTokenizer

    checkpoint = Path(checkpoint)
    if not (checkpoint / "model.safetensors").is_file():
        raise ValueError("missing model weights")
    model = Path(model)
    config = checkpoint / "tokenizer_config.json"
    if config.exists():
        kind = json.loads(config.read_text()).get("tokenizer_class", "")
        if (
            not kind.startswith("Cached")
            and config.read_bytes() != (model / config.name).read_bytes()
        ):
            raise ValueError(f"unexpected tokenizer class {kind}")
    for file in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
        shutil.copyfile(model / file, checkpoint / file)
    a, b = (
        AutoTokenizer.from_pretrained(p, local_files_only=True)
        for p in (model, checkpoint)
    )
    assert a.get_vocab() == b.get_vocab() and a.chat_template == b.chat_template
    assert a.all_special_ids == b.all_special_ids
    print("verified tokenizer", checkpoint, b.__class__.__name__)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    copy_tokenizer(MODEL, p.parse_args().checkpoint)

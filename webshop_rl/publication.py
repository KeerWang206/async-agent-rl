"""Single-writer shared safetensors slot for synchronous vLLM refreshes."""

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import torch
from safetensors.torch import save_file


class SharedActor:
    """Keep one file mapped. Never rewrite it before the worker acknowledges a load."""

    def __init__(self, directory="/dev/shm"):
        self.temp = tempfile.TemporaryDirectory(dir=directory)
        self.path = Path(self.temp.name, "actor.safetensors")
        self.views = {}
        self.lock = Lock()
        self.failed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.views.clear()
        self.temp.cleanup()
        self.failed = True

    def _initialize(self, state):
        # Have the library write the exact header and first version. Only the
        # payload is writable in later calls. Offsets are relative to the payload.
        save_file({k: t.cpu() for k, t in state.items()}, str(self.path))
        with self.path.open("rb") as f:
            count = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(count))
        data = torch.from_file(
            str(self.path),
            shared=True,
            size=self.path.stat().st_size,
            dtype=torch.uint8,
        )[8 + count :]
        if set(header) != set(state):
            raise ValueError("unexpected actor header")
        for name, source in state.items():
            desc = header[name]
            start, end = desc["data_offsets"]
            if (
                desc["dtype"] != "BF16"
                or tuple(desc["shape"]) != tuple(source.shape)
                or not 0 <= start < end <= data.numel()
                or end - start != source.numel() * source.element_size()
            ):
                raise ValueError(f"invalid actor layout for {name}")
            self.views[name] = data[start:end].view(source.dtype).view(source.shape)

    @contextmanager
    def stage(self, actor):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("previous actor publication still in progress")
        try:
            if self.failed:
                raise RuntimeError("publication slot closed or failed")
            state = {k: p.detach() for k, p in actor.named_parameters()}
            if not state or any(t.dtype != torch.bfloat16 for t in state.values()):
                raise ValueError("expected a nonempty BF16 actor")
            if not self.views:
                self._initialize(state)
            else:
                if state.keys() != self.views.keys() or any(
                    t.shape != self.views[k].shape for k, t in state.items()
                ):
                    raise ValueError("actor layout changed")
                for k, t in state.items():
                    # Blocking device-to-host copy. The worker opens a new reader
                    # only after all copies have completed and closes it on return.
                    self.views[k].copy_(t, non_blocking=False)
            yield str(self.path)
        except BaseException:
            self.failed = True
            raise
        finally:
            self.lock.release()

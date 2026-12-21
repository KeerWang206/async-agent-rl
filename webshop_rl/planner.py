"""Shape-based working-set budget for Qwen2.5-1.5B BF16 + SDPA, not a hard cap."""

from contextlib import contextmanager
from dataclasses import dataclass, field

GIB = 1 << 30


@dataclass
class Plan:
    tokens: int = 6144
    activation_gib: float = 8.0
    trace: list = field(default_factory=list, init=False)

    def __post_init__(self):
        if not 0 < self.activation_gib <= 32 or self.tokens < 1:
            raise ValueError("invalid activation allowance or token limit")

    def checkpointed(self, padded, generated, layers):
        # Reserve workspace, response projection/CE, and layer inputs.
        spare = (
            self.activation_gib * GIB
            - 0.75 * GIB
            - generated * 2_000_000
            - padded * layers * 4096
        )
        direct = int(max(0, spare) // (padded * 112 * 1024))
        return max(0, layers - direct)

    @contextmanager
    def apply(self, actor, mb):
        layers = actor.model.layers
        cost = len(mb) * max(len(t["prompt"]) + len(t["response"]) - 1 for t in mb)
        count = self.checkpointed(
            cost, sum(len(t["response"]) for t in mb), len(layers)
        )
        previous = [layer.gradient_checkpointing for layer in layers]
        if not all(previous):
            raise ValueError("enable non-reentrant checkpointing before planning")
        self.trace.append(count)
        try:
            for i, layer in enumerate(layers):
                layer.gradient_checkpointing = i < count
            yield
        finally:
            for layer, flag in zip(layers, previous, strict=True):
                layer.gradient_checkpointing = flag

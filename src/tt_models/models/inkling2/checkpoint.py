"""Read Inkling 2 Mini weights, and expand its 4-bit and 8-bit experts."""

import json
from functools import cached_property
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download

from tt_models.common.checkpoint import TensorIndex
from tt_models.models.inkling2.config import Config

MODEL = "thinkingmachines/Inkling-2-Mini"
PREFIX = "model.llm."
# The values of the 4-bit codes of NVFP4: sign, two exponent bits, one mantissa bit.
E2M1 = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    dtype=torch.float32,
)


def resolve_snapshot(model: str = MODEL, cache_dir: Path | None = None) -> Path:
    """Return the local snapshot of a model, without downloading."""
    path = Path(model)
    if path.is_dir():
        return path
    return Path(
        snapshot_download(
            model,
            cache_dir=cache_dir,
            local_files_only=True,
            allow_patterns=["*.json", "*.jinja"],
        )
    )


def nvfp4(
    values: torch.Tensor, scales: torch.Tensor, outer: torch.Tensor
) -> torch.Tensor:
    """Expand [E, N, K / 2] packed codes with a scale per 16 values and one per expert."""
    codes = values.int()
    pairs = torch.stack([E2M1[codes & 15], E2M1[codes >> 4]], -1).flatten(-2)
    blocks = pairs.unflatten(-1, (-1, 16)) * scales.float()[..., None]
    return blocks.flatten(-2) * outer.float()[:, None, None]


def mxfp8(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Expand [E, N, K] 8-bit floats with a power of two per 32 values."""
    blocks = values.float().unflatten(-1, (-1, 32))
    return (blocks * torch.exp2(scales.float() - 127)[..., None]).flatten(-2)


class Checkpoint(TensorIndex):
    """Tensors of the text model, by their name below `model.llm.`."""

    def __init__(self, model: str = MODEL, cache_dir: Path | None = None) -> None:
        """Index the tensors of a local snapshot."""
        super().__init__(resolve_snapshot(model, cache_dir))
        self.cache_name = f"inkling2-mini-{self.root.resolve().name[:12]}"

    @cached_property
    def config(self) -> Config:
        """The text model's shape."""
        raw: dict[str, Any] = json.loads((self.root / "config.json").read_bytes())
        return Config.parse(raw)

    def get(self, name: str) -> torch.Tensor:
        """Read one tensor."""
        return self.read(PREFIX + name)

    def experts(self, layer: int, name: str, rows: slice = slice(None)) -> torch.Tensor:
        """Expand some experts of a layer to fp32.

        `w13` gives [E, 2 I, H], the gate and up rows interleaved. `w2` gives [E, H, I].
        """
        prefix = f"{PREFIX}layers.{layer}.mlp.experts.{name}_weight"
        values = self.read(prefix, rows)
        scales = self.read(prefix + "_scale", rows)
        if values.dtype != torch.uint8:
            return mxfp8(values, scales)
        outer = self.read(prefix + "_amax", rows).float()
        return nvfp4(
            values,
            scales,
            outer / self.read(prefix + "_outer_scale_denominator").float(),
        )

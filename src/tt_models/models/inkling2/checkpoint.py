"""Stream one Inkling 2 Mini expert at a time from the original checkpoint."""

import torch
from transformers.core_model_loading import Inkling2LoopDequantizeExperts

from tt_models.common.checkpoint import TensorIndex


class Weights(TensorIndex):
    def _row(self, name: str, expert: int) -> torch.Tensor:
        path, offset, size, dtype, shape = self.region(name)
        if not 0 <= expert < shape[0]:
            raise IndexError(f"No expert {expert} in {name}")
        stride = size // shape[0]
        buf = bytearray(stride)
        with path.open("rb") as f:
            f.seek(offset + expert * stride)
            if f.readinto(buf) != stride:
                raise EOFError(f"Truncated {name}, expert {expert}")
        return torch.frombuffer(buf, dtype=dtype).reshape(1, *shape[1:])

    def _projection(self, name: str, expert: int) -> torch.Tensor:
        # HF 5.25.1 uses the per-expert amax to distinguish NVFP4 from MXFP8.
        keys = ["weight", "scale", "amax", "denominator"]
        tensors = {
            "weight": self._row(name, expert),
            "scale": self._row(name + "_scale", expert),
        }
        if name + "_amax" in self.weight_map:
            tensors["amax"] = self._row(name + "_amax", expert)
            tensors["denominator"] = self._row(name + "_outer_scale_denominator", 0)
        result = Inkling2LoopDequantizeExperts().convert(tensors, keys, ["out"])
        return result["out"][0]

    def expert(
        self, layer: int, expert: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return BF16 gate, up and down matrices in [out, in] order."""
        base = f"model.llm.layers.{layer}.mlp.experts."
        gate_up = self._projection(base + "w13_weight", expert)
        down = self._projection(base + "w2_weight", expert)
        # Gate and up alternate by row, not by half of the matrix.
        return gate_up[::2], gate_up[1::2], down

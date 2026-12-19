"""Vocabulary-parallel output projection shared by the target and the MTP layer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import ttnn

from tt_models.common.ops.lm_head import LmHead
from tt_models.common.ops.sampling import MAX_TOP_K, SampleHead

if TYPE_CHECKING:
    from collections.abc import Callable

    from tt_models.common.device import WeightLoader
    from tt_models.common.ops.placement import Placement


class Head:
    def __init__(
        self,
        place: Placement,
        loader: WeightLoader,
        shape: tuple[int, int],
        weight: Callable[[], torch.Tensor],
        dtype: ttnn.DataType = ttnn.bfloat8_b,
        name: str = "lm_head",
        tokens: int | None = None,
        keep: int = MAX_TOP_K,
    ):
        """weight: builds the matrix of this shape [V, H] when the weight cache misses it. tokens: the ids
        before the padding, which `top` skips. `top` keeps each row's MAX_TOP_K largest logits per chip. keep: see `SampleHead`."""
        vocab, hidden = shape
        assert vocab % (loader.tp * 32) == 0
        self.mesh = loader.mesh
        self.program = LmHead(place, hidden, vocab // loader.tp, dtype)
        # the same weight layout as `program`: both stream it as a DramLinear of 4 columns
        # in DRAM: every captured graph keeps its lists, and in L1 they would reach the kernels' buffers
        self.top = SampleHead(
            place,
            hidden,
            vocab // loader.tp,
            dtype,
            ttnn.DRAM_MEMORY_CONFIG,
            tokens,
            keep,
        )
        self.weight = self.program.upload(
            loader, name, lambda: list(weight().T.chunk(loader.tp, dim=-1))
        )

    def winners(self, best: ttnn.Tensor, rows: int):
        """Merge each chip's local argmax, breaking ties by vocabulary order."""
        pairs = ttnn.to_torch(
            best, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        )
        cells = pairs.reshape(self.mesh.get_num_devices(), -1, 2)[:, :rows]
        scores = cells[..., 0].contiguous().view(torch.float32)
        return cells[..., 1].long().gather(0, scores.argmax(0, keepdim=True))[0]

    def candidates(
        self, lists: ttnn.Tensor, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each row's largest logits of the whole vocabulary from the lists of `top`, largest
        first and of equal logits the lowest token first: float32 [rows, K] logits and int64
        [rows, K] tokens. The first K = MAX_TOP_K hold the K largest of the vocabulary."""
        chips = self.mesh.get_num_devices()
        words = ttnn.to_torch(
            lists, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        ).reshape(chips, -1, MAX_TOP_K, 2)[:, :rows]
        keys = words[..., 0].to(torch.int64) & 0xFFFFFFFF
        keys = torch.where(keys >= 1 << 31, keys - (1 << 32), keys)  # the signed keys
        tokens = words[..., 1].to(torch.int64) & 0xFFFFFFFF
        keys = keys.permute(1, 0, 2).reshape(rows, -1)
        tokens = tokens.permute(1, 0, 2).reshape(rows, -1)
        # key order with ties to the lower token: one int64 sort key
        order = torch.argsort(keys * (1 << 20) - tokens, dim=-1, descending=True)
        keys = keys.gather(1, order)[:, :MAX_TOP_K]
        tokens = tokens.gather(1, order)[:, :MAX_TOP_K]
        return _key_floats(keys), tokens


def _key_floats(keys: torch.Tensor) -> torch.Tensor:
    """The floats of the kernels' signed monotone keys (`fkey` in sample_lists.hpp)."""
    bits = torch.where(keys < 0, (1 << 31) - keys, keys)
    bits = torch.where(bits >= 1 << 31, bits - (1 << 32), bits).to(torch.int32)
    return bits.view(torch.float32)

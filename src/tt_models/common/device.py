"""Shared helpers: mesh mappers, cached weight upload, compute configs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import ttnn

from tt_models.common.ops.pair_reduce import pair_reduce

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from tt_models.common.ops.placement import Placement

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
TILE = 32


class WeightLoader:
    """Upload weights through a tensorbin cache so later loads skip host conversion.

    `build` is only called on a cache miss, so a warm start never reads the
    checkpoint for that tensor.
    """

    def __init__(self, mesh: ttnn.MeshDevice, cache_dir: Path):
        self.mesh = mesh
        self.cache_dir = Path(cache_dir)
        self.tp = mesh.get_num_devices()

    def _cached(self, name: str) -> bool:
        return any(self.cache_dir.glob(f"{name}_dtype_*.tensorbin"))

    def put(
        self,
        name: str,
        build: Callable[[], torch.Tensor],
        dtype: ttnn.DataType = ttnn.bfloat16,
        shard_dim: int | None = None,
        layout: ttnn.Layout = ttnn.TILE_LAYOUT,
        memory_config: ttnn.MemoryConfig = DRAM,
    ) -> ttnn.Tensor:
        if shard_dim is None:
            mapper = ttnn.ReplicateTensorToMesh(self.mesh)
        else:
            mapper = ttnn.ShardTensorToMesh(self.mesh, dim=shard_dim)
        tensor = None if self._cached(name) else build()
        return ttnn.as_tensor(
            tensor,
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            mesh_mapper=mapper,
            memory_config=memory_config,
            cache_file_name=str(self.cache_dir / name),
        )


def compute_config(
    fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi2,
    fp32_acc: bool = True,
    packer_l1_acc: bool = True,
    approx: bool = False,
) -> ttnn.WormholeComputeKernelConfig:
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fidelity,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32_acc,
        packer_l1_acc=packer_l1_acc,
    )


MAX_CONFIG_ROWS = 32  # tile rows
# HiFi3 is the highest fidelity used: on Wormhole, HiFi4 with fp32 accumulation
# gives rare matmul outputs off by powers of two (tenstorrent/tt-metal#38306).
HIFI3 = compute_config(ttnn.MathFidelity.HiFi3)
HIFI2 = compute_config(ttnn.MathFidelity.HiFi2)
LOFI = compute_config(ttnn.MathFidelity.LoFi)


def matmul_config(
    a: ttnn.Tensor, w: ttnn.Tensor
) -> ttnn.MatmulMultiCoreReuseMultiCastProgramConfig:
    """Program of a @ w that does not depend on the number of rows, so that a token gives the same bits
    in every prefill pass."""
    rows, k, n = a.shape[2] // TILE, a.shape[3] // TILE, w.shape[3] // TILE
    assert rows <= MAX_CONFIG_ROWS
    cols = -(-n // 8)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(8, 8),
        in0_block_w=k // 8
        if k % 8 == 0
        else next(d for d in (11, 7, 5, 3, 2, 1) if k % d == 0),
        out_subblock_h=1,
        out_subblock_w=next(s for s in (4, 3, 2, 1) if cols % s == 0),
        per_core_M=-(-rows // 8),
        per_core_N=cols,
        transpose_mcast=False,
        fused_activation=None,
    )


def norm_weight(w: torch.Tensor) -> torch.Tensor:
    """RMSNorm weights go to device as ROW_MAJOR [1, 1, dim/32, 32]."""
    return w.float().reshape(1, 1, -1, TILE)


def all_reduce(
    place: Placement, x: ttnn.Tensor, memory_config: ttnn.MemoryConfig = DRAM
) -> ttnn.Tensor:
    """Sum of `x` over both chips; `x` is freed."""
    out = pair_reduce(place, x, memory_config)
    x.deallocate(True)
    return out

"""TTNN pieces that the target and the drafter share."""

import math
from collections.abc import Callable

import torch
import ttnn

from tt_models.common.device import HIFI3, TILE, matmul_config, norm_weight
from tt_models.common.ops.norm import gamma_tile_row, rms_norm

EPSILON = 1e-6
GRID = 64  # cores
WIDE = 32  # output tiles that are worth all cores
BLOCK_TILES = 128  # most weight tiles of a matmul block on a core
BF16, F32, RM = ttnn.bfloat16, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


class Norm:
    """Scale rows to a mean square of one, and then by a weight."""

    def __init__(
        self,
        put: Callable[..., ttnn.Tensor],
        name: str,
        weight: Callable[[], torch.Tensor],
    ) -> None:
        """Upload the weight [C] in the layout of each program."""
        self.sticks = put(name, lambda: norm_weight(weight()), layout=RM)
        self.tiles = put(f"{name}_tiles", lambda: gamma_tile_row(weight()))

    def __call__(
        self, x: ttnn.Tensor, memory: ttnn.MemoryConfig = DRAM
    ) -> ttnn.Tensor:
        """Normalize [1, N, T, C]."""
        if x.shape[1] == 1 and x.shape[2] == TILE:
            # TTNN's program would run on one core.
            return rms_norm(x, self.tiles, EPSILON, memory)
        return rms(x, self.sticks)


def rms(x: ttnn.Tensor, weight: ttnn.Tensor | None = None) -> ttnn.Tensor:
    """`Norm` for any shape."""
    return ttnn.rms_norm(
        x,
        weight=weight,
        epsilon=EPSILON,
        memory_config=DRAM,
        compute_kernel_config=HIFI3,
    )


def linear(
    x: ttnn.Tensor,
    w: ttnn.Tensor,
    dtype: ttnn.DataType = BF16,
    activation: str | None = None,
) -> ttnn.Tensor:
    """x @ w for few or many rows."""
    inner, cols = w.shape[2] // TILE, w.shape[3] // TILE
    if x.shape[2] == TILE and cols >= WIDE:
        # The 2D program gives a single row to 8 cores. This one splits the columns over all of them.
        per = -(-cols // GRID)
        config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(8, 8),
            in0_block_w=math.gcd(inner, 8),
            out_subblock_h=1,
            out_subblock_w=next(s for s in (4, 3, 2, 1) if per % s == 0),
            per_core_M=1,
            per_core_N=per,
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=True,
        )
    else:
        config = matmul_config(x, w)
        # The widest projections would not fit in L1 with the usual block.
        config.in0_block_w = next(
            b
            for b in range(config.in0_block_w, 0, -1)
            if inner % b == 0 and b * config.per_core_N <= BLOCK_TILES
        )
    return ttnn.linear(
        x,
        w,
        program_config=config,
        compute_kernel_config=HIFI3,
        memory_config=DRAM,
        dtype=dtype,
        activation=activation,
    )


def clip(x: ttnn.Tensor, threshold: float, scale: float = 1.0) -> ttnn.Tensor:
    """Shrink rows longer than the threshold, and scale all rows."""
    square = ttnn.sum(ttnn.square(x), -1, keepdim=True, compute_kernel_config=HIFI3)
    factor = ttnn.multiply(ttnn.rsqrt(ttnn.add(square, 1e-6)), threshold * scale)
    return ttnn.multiply(x, ttnn.minimum(factor, scale))


def weighted(
    values: ttnn.Tensor, weights: ttnn.Tensor, memory: ttnn.MemoryConfig = DRAM
) -> ttnn.Tensor:
    """Sum of values [1, N, T, C] times weights that broadcast to them, over N."""
    return ttnn.sum(
        ttnn.multiply(values, weights),
        1,
        keepdim=True,
        compute_kernel_config=HIFI3,
        memory_config=memory,
    )


def columns(x: ttnn.Tensor, start: int, end: int) -> ttnn.Tensor:
    """x[..., start:end]."""
    s = x.shape
    return ttnn.slice(x, [0, 0, 0, start], [s[0], s[1], s[2], end], memory_config=DRAM)


def split_heads(x: ttnn.Tensor, heads: int) -> ttnn.Tensor:
    """[1, 1, T, heads * D] -> [1, heads, T, D] for a D of whole tiles."""
    return ttnn.experimental.nlp_create_qkv_heads(
        x, num_heads=heads, num_kv_heads=0, transpose_k_heads=False, memory_config=DRAM
    )[0]

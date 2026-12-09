"""Causal conv of prefill: the GDN conv (4 taps) over the rows of a pass, then silu.

One program on all cores; a unit is a channel tile column and a run of its row tiles (see
`kernels/causal_conv.cpp`). Time shifts are matmuls with 0/1 tiles, exact in fp32 dest.
"""

from pathlib import Path

import torch
import ttnn

from tt_models.models.gemma4.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
    source,
)
from tt_models.models.gemma4.ops.program import kernel as _kernel

KERNELS = Path(__file__).with_name("kernels")
TILE = 32
TAPS = 4
ROWS_PER_UNIT = 8  # row tiles per unit


def shift_tiles() -> torch.Tensor:
    """[1, 1, 10 * 32, 32]: D_0..D_3 (row t - s to t), U_1..U_3 (row 32 + t - s of the tile above to
    t), V_1..V_3 (row 3 + t - s of the history tile to t)."""
    out = torch.zeros(10, TILE, TILE)
    for s in range(TAPS):
        for t in range(s, TILE):
            out[s, t, t - s] = 1
    for s in range(1, TAPS):
        for t in range(s):
            out[TAPS + s - 1, t, TILE + t - s] = 1
            out[2 * TAPS - 1 + s - 1, t, 3 + t - s] = 1
    return out.reshape(1, 1, -1, TILE)


def tap_tiles(taps: torch.Tensor) -> torch.Tensor:
    """[..., 4 * 32, C] from taps [..., 4, C]: tile row j repeats tap j."""
    return taps.repeat_interleave(TILE, dim=-2)


def causal_conv(x, hist, taps, shifts, channels: int):
    """x [1, 1, T, N] bf16 TILE, channels in its first `channels` columns; hist [1, 1, 32, C], rows
    0..2 the three inputs before row 0; taps from `tap_tiles`; shifts from `shift_tiles`.

    Returns silu(conv) [1, 1, T, C] bf16 TILE.
    """
    mesh = x.device()
    T = x.shape[2]
    c_t, r_t = channels // TILE, T // TILE
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, channels]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    units = [
        (c, r, min(r + ROWS_PER_UNIT, r_t))
        for r in range(0, r_t, ROWS_PER_UNIT)
        for c in range(c_t)
    ]
    cores = grid_cores(mesh)
    cores = cores[: min(len(cores), len(units))]
    where = core_set(cores)
    share = {c: [] for c in cores}
    for i, unit in enumerate(units):
        share[cores[i % len(cores)]] += unit
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [
        cb(0, 2, bf16, where),
        cb(1, TAPS, bf16, where),
        cb(2, 10, bf16, where),
        cb(3, TAPS, f32, where),
        cb(4, TAPS, f32, where),
        cb(16, 2, bf16, where),
    ]
    addr = [t.buffer_address() for t in (x, hist, taps, shifts)]
    rt = {c: addr + [len(u) // 3, *u] for c, u in share.items()}
    # the row tiles key the program cache: the runtime arguments' length depends on them
    ct = [x.shape[3] // TILE, c_t, r_t]
    path = source(KERNELS, "causal_conv.cpp")
    kernels = [
        _kernel(
            path,
            where,
            ttnn.ReaderConfigDescriptor(),
            ct + accessor_args(x, hist, taps, shifts),
            rt,
            [("READER", "1")],
        ),
        _kernel(
            path,
            where,
            ttnn.WriterConfigDescriptor(),
            ct + accessor_args(out),
            {c: [out.buffer_address(), *v[1:]] for c, v in rt.items()},
        ),
        _kernel(
            source(KERNELS, "causal_conv_compute.cpp"),
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True),
            [r_t],
            rt,
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([x, hist, taps, shifts, out], program)

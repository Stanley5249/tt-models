"""A causal convolution over the last four tokens (kernels/convolve*)."""

import ttnn

from tt_models.common.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    row_tiles,
    tile_rows,
)
from tt_models.models.inkling2.ops import kernel
from tt_models.models.inkling2.ops.attend import split
from tt_models.models.inkling2.ops.parts import RECORD, TILE

TAPS = 4
LAGS = TAPS - 1
PER_TILE = 8  # snapshots in a tile row of the state


def state_shape(lanes: int, snapshots: int, channels: int) -> list[int]:
    """The shape of the state: the latest inputs of every lane, then the snapshots."""
    return [1, 1, (lanes + -(-snapshots // PER_TILE)) * TILE, channels]


def convolve(
    x: ttnn.Tensor,
    state: ttnn.Tensor,
    taps: ttnn.Tensor,
    parts: ttnn.Tensor,
    lanes: int,
    change: ttnn.Tensor | None = None,
    memory: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
) -> ttnn.Tensor:
    """Convolve the rows of a pass and keep their inputs for the next one.

    x [1, 1, T, C]. state: see `state_shape`. taps [1, 4, 1, C]: the factor per lag. parts: a `parts_page`.
    change [1, 1, T, 32]: for head h of 128 channels, column 4 h + lag adds to the factor.
    """
    mesh = x.device()
    width, rows = x.shape[3] // TILE, x.shape[2] // TILE
    count = parts.shape[3] // RECORD
    out = ttnn.allocate_tensor_on_device(
        x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, memory
    )
    work = split(width, mesh)
    where = core_set(c for c, _, _ in work)
    extra = change if change is not None else x
    changes = int(change is not None)
    io = (x, state, taps, parts, extra)
    read = [t.buffer_address() for t in io]
    kernels = [
        kernel(
            "convolve_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            [width, count, rows, lanes, changes, *accessor_args(*io)],
            {c: [*read, first, n] for c, first, n in work},
        ),
        kernel(
            "convolve_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            [width, rows, *accessor_args(out)],
            {c: [out.buffer_address(), first, n] for c, first, n in work},
        ),
        kernel(
            "convolve_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3),
            [rows, changes],
            {c: [n] for c, _, n in work},
        ),
    ]
    bf16 = ttnn.bfloat16
    cbs = [
        cb(0, rows * TAPS, bf16, where),
        cb(1, TAPS, bf16, where),
        cb(2, 1, ttnn.uint32, where, 4 * RECORD * count),
        cb(3, rows * TAPS, bf16, where),
        cb(4, 2 * rows + -(-2 * count * LAGS // 32), bf16, where),
        cb(16, rows, bf16, where),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([x, state, taps, parts, extra, out], program)


def advance(
    residual: ttnn.Tensor | None,
    x: ttnn.Tensor,
    state: ttnn.Tensor,
    taps: ttnn.Tensor,
    parts: ttnn.Tensor,
    lanes: int,
) -> ttnn.Tensor:
    """`convolve` of x in a decode step, plus a residual, for `row_tiles` tensors (kernels/window.hpp)."""
    mesh, each = x.device(), 2
    width, rows = x.shape[2], tile_rows(x)
    count = parts.shape[3] // RECORD
    out = row_tiles(mesh, width, rows)
    work = split(width // each, mesh)
    where = core_set(c for c, _, _ in work)
    adds = int(residual is not None)
    io = (x, state, taps, parts, residual if residual is not None else x)
    read = [t.buffer_address() for t in io]
    bf16, u32 = ttnn.bfloat16, ttnn.uint32
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "advance_reader.cpp",
                where,
                ttnn.ReaderConfigDescriptor(),
                [width, count, lanes, rows, each, adds, *accessor_args(*io)],
                {c: [*read, first * each] for c, first, _ in work},
            ),
            kernel(
                "advance_writer.cpp",
                where,
                ttnn.WriterConfigDescriptor(),
                [rows, each, *accessor_args(out)],
                {c: [out.buffer_address(), first * each] for c, first, _ in work},
            ),
            kernel(
                "advance_compute.cpp",
                where,
                compute_config(ttnn.MathFidelity.HiFi3),
                [each, adds],
            ),
        ],
        semaphores=[],
        cbs=[
            *(cb(i, each * TAPS, bf16, where, rows=rows) for i in (0, 1)),
            cb(2, 1, u32, where, 4 * RECORD * count),
            cb(4, 1, u32, where, each * 2 * count * LAGS * 64),
            *(cb(i, each, bf16, where, rows=rows) for i in (5, 16)),
        ],
    )
    return ttnn.generic_op([*io, out], program)

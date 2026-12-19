"""What a decode step does with the projections of the heads, in one program (kernels/heads.hpp)."""

import math
from dataclasses import dataclass

import ttnn

from tt_models.common.ops.norm import f32_bits
from tt_models.common.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
    row_tiles,
    tile_rows,
)
from tt_models.models.inkling2.ops import kernel
from tt_models.models.inkling2.ops.attend import KV, Cache, Columns, scratch
from tt_models.models.inkling2.ops.convolve import LAGS, TAPS
from tt_models.models.inkling2.ops.parts import RECORD, TILE

EPSILON = 1e-6


@dataclass(frozen=True)
class Limits:
    """Rows of queries and keys longer than `qk`, and those of r longer than `r`, shrink to that length."""

    qk: float
    r: float


def prepare_heads(
    x: ttnn.Tensor,
    at: Columns,
    limits: Limits,
    cache: Cache,
    state: ttnn.Tensor,
    taps: ttnn.Tensor,
    parts: ttnn.Tensor,
    pages: ttnn.Tensor,
    lanes: int,
    tau: ttnn.Tensor | None,
    *,
    change: bool,
) -> ttnn.Tensor:
    """Convolve, normalize and store the keys and values, and limit and scale the queries and r.

    x: the projections as `row_tiles`. state, taps: of the keys' heads and then the values'. tau [1, 1, 1, 32]: the score
    scale per row as float32. change: whether the factors of the convolution change with the row. Returns `row_tiles` of
    the queries times dim^-0.5, then of r.
    """
    mesh, rows, dt = x.device(), tile_rows(x), at.dt
    count = parts.shape[3] // RECORD
    out = row_tiles(mesh, at.heads * (dt + 1), rows)
    cores = grid_cores(mesh, 2 * at.kv_heads + at.heads)
    keys, queries = cores[: 2 * at.kv_heads], cores[2 * at.kv_heads :]
    where, others = core_set(keys), core_set(queries)
    bf16, f32, u32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
    width = 2 * at.kv_heads * dt
    program = ttnn.ProgramDescriptor(
        kernels=[],
        semaphores=[],
        cbs=[
            cb(0, dt * TAPS, bf16, where, rows=rows),
            cb(1, dt * TAPS, bf16, where, rows=rows),
            cb(2, 1, u32, where, 4 * RECORD * count),
            cb(3, TAPS, bf16, where, rows=rows),
            cb(4, 1, u32, where, dt * 2 * count * LAGS * 64 + rows * 32),
            cb(8, dt, f32, where, rows=rows),
            cb(11, 1, u32, where, 4 * RECORD * count),
            cb(12, 1, u32, where, scratch(pages)),
            cb(13, dt, KV, where),
            cb(16, dt, KV, where),  # see keys_writer.cpp
            cb(0, dt + 1, bf16, others, rows=rows),
            cb(4, 1, u32, others, 4 * TILE),
            cb(7, 1, f32, others, rows=rows),
            cb(16, dt + 1, bf16, others, rows=rows),
            *(
                descriptor
                for cores_ in (where, others)
                for descriptor in (
                    cb(6, 1, bf16, cores_),
                    cb(9, 1, f32, cores_, rows=rows),
                    cb(10, 2, f32, cores_, rows=rows),
                )
            ),
        ],
    )
    reader_io = (x, state, taps, parts)
    writer_io = (cache.k, parts, pages)
    reader: dict[ttnn.CoreCoord, list[int]] = {}
    writer: dict[ttnn.CoreCoord, list[int]] = {}
    norms: dict[ttnn.CoreCoord, list[int]] = {}
    never = 1e30
    norm_of = [
        [1.0, EPSILON, limits.qk, 1.0],
        [1 / (dt * TILE), EPSILON, 1.0, never],
    ]
    for i, core in enumerate(keys):
        stream, head = divmod(i, at.kv_heads)
        first, moved = [(at.k, at.k_change), (at.v, at.v_change)][stream]
        target = [cache.k, cache.v][stream]
        reader[core] = [t.buffer_address() for t in reader_io]
        reader[core] += [first + head * dt, i * dt, moved, head * TAPS]
        writer[core] = [t.buffer_address() for t in (target, parts, pages)]
        writer[core] += [cache.group * lanes, head]
        norms[core] = [f32_bits(v) for v in norm_of[stream]]
    common, scaled = [dt, rows, int(change)], int(tau is not None)
    math_config = compute_config(ttnn.MathFidelity.HiFi3, full_sync=True)
    program.kernels = [
        kernel(
            "keys_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            [*common, width, count, lanes, *accessor_args(*reader_io)],
            reader,
        ),
        kernel(
            "keys_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            [*common, count, at.kv_heads, *accessor_args(*writer_io)],
            writer,
        ),
        kernel("keys_compute.cpp", where, math_config, common, norms),
    ]
    common = [dt, rows, scaled]
    scales = tau if tau is not None else parts
    by_dim = 1 / math.sqrt(dt * TILE)
    limit = [1.0, EPSILON, limits.qk * by_dim, by_dim, 1.0, EPSILON, limits.r, 1.0]
    program.kernels = [
        *program.kernels,
        kernel(
            "queries_reader.cpp",
            others,
            ttnn.ReaderConfigDescriptor(),
            [*common, *accessor_args(x, scales)],
            {
                c: [
                    x.buffer_address(),
                    scales.buffer_address(),
                    at.q + h * dt,
                    at.r + h,
                ]
                for h, c in enumerate(queries)
            },
        ),
        kernel(
            "queries_writer.cpp",
            others,
            ttnn.WriterConfigDescriptor(),
            [*common, *accessor_args(out)],
            {
                c: [out.buffer_address(), h * dt, at.heads * dt + h]
                for h, c in enumerate(queries)
            },
        ),
        kernel(
            "queries_compute.cpp",
            others,
            math_config,
            common,
            {c: [f32_bits(v) for v in limit] for c in queries},
        ),
    ]
    tensors = [x, state, taps, parts, pages, scales, cache.k, cache.v, out]
    return ttnn.generic_op(tensors, program)

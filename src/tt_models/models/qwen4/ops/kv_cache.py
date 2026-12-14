"""The decode cache update of K and V caches in different data types (`kv_rows.cpp`).

ttnn's `paged_fused_update_cache` packs both caches in the first cache's type, so it takes one type
for both. This program writes each lane's rows into its K cache on the lane's K core and into its V
cache on its V core, each in the type of its own cache.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ttnn

from tt_models.common.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    core_set,
)
from tt_models.models.qwen4.ops import kernel

if TYPE_CHECKING:
    from tt_models.common.ops.placement import Placement


# a cache type's (bytes of a face row's values, bytes of shared exponents, BFP mantissa bits)
FORMATS = {
    ttnn.bfloat16: (32, 0, 0),
    ttnn.bfloat8_b: (16, 64, 7),
    ttnn.bfloat4_b: (8, 64, 3),
}


def write_kv(
    place: Placement,
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    k_cache: ttnn.Tensor,
    v_cache: ttnn.Tensor,
    pos: ttnn.Tensor,
    table: ttnn.Tensor,
    rows: int,
):
    """Write the K and V rows of each lane into the paged caches [blocks, 1, 64, 256], as
    `paged_fused_update_cache` with `rows_per_user=rows` does. k and v: [1, lanes, rows * 32, 256]
    as `qkv_heads` leaves them, lane b's shard on core b of the first and second `lanes` cores of
    `place.cores`. pos: int32 [lanes * rows], -1 skips a row; table: int32 [lanes, width]."""
    lanes = k.shape[1]
    assert k_cache.shape[1] == 1, "one KV head per chip"
    cores = place.cores(2 * lanes)
    pos_bytes = pos.shape[-1] * 4
    table_bytes = table.shape[-1] * 4
    assert table_bytes % 32 == 0
    io = [k, v, k_cache, v_cache, pos, table]
    kernels = []
    region = 0
    for t, cache, mine in ((k, k_cache, cores[:lanes]), (v, v_cache, cores[lanes:])):
        page = TILE_BYTES[cache.dtype]
        row, exp, mbits = FORMATS[cache.dtype]
        size = -(-pos_bytes // 32) * 32 + 32 + 4 * page
        region = max(region, size)
        rt = {
            core: [
                cache.buffer_address(),
                pos.buffer_address(),
                table.buffer_address(),
                t.buffer_address(),
                b,
            ]
            for b, core in enumerate(mine)
        }
        configs = (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
        for half, config in enumerate(configs):
            ct = [page, row, exp, mbits, rows, pos_bytes, table_bytes, half]
            kernels.append(
                (core_set(mine), config, ct, accessor_args(cache, pos, table), rt)
            )
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel("kv_rows.cpp", where, config, ct + [region] + acc, rt)
            for where, config, ct, acc, rt in kernels
        ],
        semaphores=[],
        cbs=[cb(0, 1, ttnn.uint32, core_set(cores), page_size=2 * region)],
    )
    ttnn.generic_op(io, program)


def fill_kv(
    cores: list[ttnn.CoreCoord],
    t: ttnn.Tensor,
    cache: ttnn.Tensor,
    table: ttnn.Tensor,
    first: int,
    n: int,
):
    """Write rows 0 .. n of a prefill pass t [1, 1, T, 256] (bf16 TILE in DRAM) to positions
    first .. first + n of a lane's paged cache [blocks, 1, 64, 256] through its `table` (int32
    [1, width]), keeping the cached rows around them (see kv_fill.cpp). The program depends on T
    only, since ttnn's paged_fill_cache needs whole blocks: shifting the rows onto them took ops
    whose programs depend on the position, and every program keeps its binaries in DRAM."""
    assert cache.shape[1] == 1, "one KV head per chip"
    assert t.shape[3] == 256
    T = t.shape[2]
    cores = cores[: min(len(cores), T // 32 + 1)]
    page = TILE_BYTES[cache.dtype]
    row, exp, mbits = FORMATS[cache.dtype]
    table_bytes = table.shape[-1] * 4
    assert table_bytes % 32 == 0
    region = 32 + 4 * page + 2 * 4 * TILE_BYTES[ttnn.bfloat16]
    lo, hi = first // 32, -(-(first + n) // 32)  # the positions' tile rows
    span = [
        (lo + (hi - lo) * i // len(cores), lo + (hi - lo) * (i + 1) // len(cores))
        for i in range(len(cores))
    ]
    addr = [
        t.buffer_address(),
        cache.buffer_address(),
        table.buffer_address(),
        first,
        n,
    ]
    rt = {c: addr + list(span[i]) for i, c in enumerate(cores)}
    where = core_set(cores)
    acc = accessor_args(t, cache, table)
    configs = (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "kv_fill.cpp",
                where,
                config,
                [page, row, exp, mbits, table_bytes, half, region] + acc,
                rt,
            )
            for half, config in enumerate(configs)
        ],
        semaphores=[],
        cbs=[cb(0, 1, ttnn.uint32, where, page_size=2 * region)],
    )
    ttnn.generic_op([t, cache, table], program)


def shift_rows(
    cores: list[ttnn.CoreCoord],
    src: ttnn.Tensor,
    rows: int,
    src0: int,
    dst0: int,
    count: int,
) -> ttnn.Tensor:
    """Rows src0 .. src0 + count of each batch of src [..., RS, W] (bf16 row-major in DRAM) at rows
    dst0 .. of a new [..., rows, W], zeros elsewhere (see row_shift.cpp). Unlike slice, pad and
    concat, whose programs depend on the offsets, its program depends on the shapes only."""
    shape = list(src.shape)
    RS, W = shape[-2], shape[-1]
    assert src.layout == ttnn.ROW_MAJOR_LAYOUT
    assert src.dtype == ttnn.bfloat16
    assert min(src0, dst0) >= 0
    assert src0 + count <= RS
    assert dst0 + count <= rows
    dst = ttnn.allocate_tensor_on_device(
        ttnn.Shape([*shape[:-2], rows, W]),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        src.device(),
        ttnn.DRAM_MEMORY_CONFIG,
    )
    total = rows
    for d in shape[:-2]:
        total *= d
    cores = cores[: min(len(cores), -(-total // 8))]
    stage = 16
    row_bytes = W * 2
    aligned = -(-row_bytes // 32) * 32
    span = [
        (total * i // len(cores), total * (i + 1) // len(cores))
        for i in range(len(cores))
    ]
    addr = [src.buffer_address(), dst.buffer_address(), src0, dst0, count]
    where = core_set(cores)
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "row_shift.cpp",
                where,
                ttnn.ReaderConfigDescriptor(),
                [row_bytes, RS, rows, stage] + accessor_args(src, dst),
                {c: addr + list(span[i]) for i, c in enumerate(cores)},
            )
        ],
        semaphores=[],
        cbs=[cb(0, 1, ttnn.uint32, where, page_size=aligned * (stage + 1))],
    )
    ttnn.generic_op([src, dst], program)
    return dst

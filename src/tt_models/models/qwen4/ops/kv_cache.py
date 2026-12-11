"""The decode cache update of K and V caches in different data types (`kv_rows.cpp`).

ttnn's `paged_fused_update_cache` packs both caches in the first cache's type, so it takes one type
for both. This program writes each lane's rows into its K cache on the lane's K core and into its V
cache on its V core, each in the type of its own cache.
"""

from pathlib import Path

import ttnn

from tt_models.models.gemma4.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    core_set,
    kernel,
    source,
)

KERNELS = Path(__file__).with_name("kernels")
# a cache type's (bytes of a face row's values, bytes of shared exponents, BFP mantissa bits)
FORMATS = {
    ttnn.bfloat16: (32, 0, 0),
    ttnn.bfloat8_b: (16, 64, 7),
    ttnn.bfloat4_b: (8, 64, 3),
}


def write_kv(
    place,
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
            kernel(
                source(KERNELS, "kv_rows.cpp"), where, config, ct + [region] + acc, rt
            )
            for where, config, ct, acc, rt in kernels
        ],
        semaphores=[],
        cbs=[cb(0, 1, ttnn.uint32, core_set(cores), page_size=2 * region)],
    )
    ttnn.generic_op(io, program)

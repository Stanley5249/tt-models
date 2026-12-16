"""Relative attention, and the paged keys and values it reads. Prefill and decode share both programs."""

from dataclasses import dataclass

import torch
import ttnn

from tt_models.common.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
    row_tiles,
    tile_rows,
)
from tt_models.models.inkling2.ops import kernel
from tt_models.models.inkling2.ops.parts import RECORD, TILE

KV = ttnn.bfloat8_b
DRAM = ttnn.DRAM_MEMORY_CONFIG
CHUNK = 8  # key tiles per step: what dest holds
EXTENT = 1024  # distances with a learned bias, and the window of the local layers
WINDOW = EXTENT // TILE + 2  # key tiles that the table covers, see kernels/attend.hpp
STEP_ROWS = 8  # most rows per lane of a decode step
PLACES = (
    TILE + STEP_ROWS
)  # places of a query: a step's rows may reach into the next tile
BLOCK = 64  # positions of a block
CORES = 64
MASKED = -200.0  # exp of any score plus this is zero


def distance_table(
    bias: torch.Tensor, *, local: bool, window: int | None = None
) -> torch.Tensor:
    """The table of kernels/attend.hpp from the bias vectors [D, extent].

    Its matmul with the diagonal of r and an identity adds to the score of query place i and key column
    c of the window the bias for their distance, and a large negative number where the query must
    not read the column. window: how many positions a local query reads, if not the extent of the bias.
    """
    d_rel, extent = bias.shape
    inner = PLACES * d_rel
    out = torch.zeros(inner + 2 * TILE, WINDOW * TILE)
    keys = torch.arange(WINDOW * TILE)
    for place in range(PLACES):
        distance = (WINDOW - 2) * TILE + place - keys
        near = (distance >= 0) & (distance < extent)
        out[place * d_rel : (place + 1) * d_rel, near] = bias[:, distance[near]].float()
        hidden = distance < 0
        if local:
            hidden |= distance >= (window or extent)
        out[inner + place, hidden] = MASKED
    return transposed_tiles(out)


def transposed_tiles(x: torch.Tensor) -> torch.Tensor:
    """Transpose within every tile: the matmul that reads the keys transposes its tiles."""
    rows, cols = x.shape[0] // TILE, x.shape[1] // TILE
    tiles = x.reshape(rows, TILE, cols, TILE).permute(0, 3, 2, 1)
    return tiles.reshape(rows * TILE, cols * TILE)


@dataclass(frozen=True)
class Cache:
    """The keys and values of one visit: [blocks, heads, BLOCK, dim] each, see kernels/paged.hpp.

    Page tables are one uint32 tensor [1, 1, groups * lanes, blocks of a sequence]. `group` is the visit's.
    """

    k: ttnn.Tensor
    v: ttnn.Tensor
    group: int
    local: bool


@dataclass(frozen=True)
class Columns:
    """Where the width tiles of the projections of a chip start in the tensor that holds all of them.

    Every head has `dt` tiles of q, gate, k and v, and one of r and of the sink. `k_change` and `v_change` are one tile
    with four columns per head, which add to the factors of its convolution.
    """

    heads: int
    kv_heads: int
    dt: int
    q: int
    gate: int
    r: int
    sink: int
    k: int
    k_change: int
    v: int
    v_change: int


def split(work: int, mesh: ttnn.MeshDevice) -> list[tuple[ttnn.CoreCoord, int, int]]:
    """(core, first unit, units) of an even split over the grid."""
    cores = grid_cores(mesh)
    n = min(work, len(cores))
    ends = [work * (i + 1) // n for i in range(n)]
    return [(c, a, b - a) for c, a, b in zip(cores, [0, *ends], ends, strict=False)]


def scratch(pages: ttnn.Tensor) -> int:
    """Bytes of a buffer for a row of a page table."""
    return pages.shape[3] * 4 + 64


def store(
    cache: Cache,
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    parts: ttnn.Tensor,
    pages: ttnn.Tensor,
    lanes: int,
) -> None:
    """Write the keys and values [1, heads, T, dim] of a pass. parts: a `parts_page` on the device."""
    heads, rows, dt = k.shape[1], k.shape[2] // TILE, k.shape[3] // TILE
    count = parts.shape[3] // RECORD
    work = split(heads * count, k.device())
    where = core_set(c for c, _, _ in work)
    size = TILE_BYTES[KV]
    kernels = []
    tensors = [
        (k, cache.k, ttnn.ReaderConfigDescriptor()),
        (v, cache.v, ttnn.WriterConfigDescriptor()),
    ]
    for i, (source, target, config) in enumerate(tensors):
        ct = [size, dt, i, 2 + i, 4 + i, count, heads]
        ct += accessor_args(source, target, parts, pages)
        head = [t.buffer_address() for t in (source, target, parts, pages)]
        rt = {c: [*head, rows, cache.group * lanes, first, n] for c, first, n in work}
        kernels.append(kernel("store.cpp", where, config, ct, rt))
    cbs = [cb(i, 2 * dt, KV, where) for i in range(2)]
    cbs += [cb(2 + i, 1, ttnn.uint32, where, 4 * RECORD * count) for i in range(2)]
    # a part reaches into two blocks at most
    cbs += [cb(4 + i, 1, ttnn.uint32, where, 128) for i in range(2)]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.generic_op([k, v, parts, pages, cache.k, cache.v], program)


def attend_rows(
    prepared: ttnn.Tensor,
    projections: ttnn.Tensor,
    at: Columns,
    cache: Cache,
    table: ttnn.Tensor,
    parts: ttnn.Tensor,
    pages: ttnn.Tensor,
    lanes: int,
    step_rows: int,
) -> ttnn.Tensor:
    """`attend` in a decode step, times the sigmoid of the gates, for `row_tiles` tensors.

    prepared: of `prepare_heads`. projections: its input. Returns the heads side by side.
    """
    return attend(
        prepared,
        prepared,
        projections,
        cache,
        table,
        parts,
        pages,
        lanes,
        step_rows,
        at=at,
    )


def attend(
    q: ttnn.Tensor,
    r: ttnn.Tensor,
    sink: ttnn.Tensor,
    cache: Cache,
    table: ttnn.Tensor,
    parts: ttnn.Tensor,
    pages: ttnn.Tensor,
    lanes: int,
    step_rows: int | None = None,
    *,
    block: bool = False,
    at: Columns | None = None,
) -> ttnn.Tensor:
    """Attend from the rows of a pass, whose keys and values are in the cache already.

    q [1, heads, T, dim] holds the queries times dim^-0.5, r [1, heads, T, 32] their 16 coefficients
    of the distance bias, and sink [1, heads, T, 32] the sink in its first column.  parts: a `parts_page`. step_rows: the most rows per lane of a decode
    step, None for a prefill pass. block: the rows of a lane also read the later ones. at: see `attend_rows`.
    Returns [1, heads, T, dim], whose rows outside the parts are undefined.
    """
    mesh = q.device()
    if at:
        heads, dt, live = at.heads, at.dt, tile_rows(q)
        rows = heads  # what the reader gets for the tile rows of a pass
    else:
        heads, rows, dt = q.shape[1], q.shape[2] // TILE, q.shape[3] // TILE
        live = TILE
    kv_heads = cache.k.shape[1]
    shared = heads // kv_heads
    count = parts.shape[3] // RECORD
    table_rows = table.shape[2] // TILE - 2
    if step_rows is None:
        part_rows, rt_tiles, mask_tiles = TILE, TILE // 2, 1
    else:
        # r of `step_rows` places, from any place on
        part_rows, rt_tiles = step_rows, step_rows // 2 + 1
        mask_tiles = 1 if step_rows == 1 else 2
    near_in, vt = rt_tiles + mask_tiles, dt + 1
    # Programs with short tiles need some height for the math.
    high = max(step_rows or TILE, 4) if at else TILE
    if at:
        out = row_tiles(mesh, heads * dt, live)
    else:
        out = ttnn.allocate_tensor_on_device(
            q.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, DRAM
        )
    units = kv_heads * count
    if units > CORES:
        raise ValueError(f"{units} units for {CORES} cores")
    # The sums of every round take 60 KB, and a prefill pass needs more room for the table.
    most = 4 if step_rows is None else 16
    rounds = min(CORES // units, most).bit_length() - 1
    shards = 1 << rounds
    cores = grid_cores(mesh)[: units * shards]
    where = core_set(cores)
    bf16, f32, u32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32

    def buffer(index: int, tiles: int, fmt: ttnn.DataType) -> ttnn.CBDescriptor:
        return cb(index, tiles, fmt, where, rows=high)

    cbs = [
        buffer(0, shared * dt, bf16),
        buffer(1, shared * near_in, bf16),
        cb(2, near_in * WINDOW, KV, where),
        cb(3, 2 * dt * CHUNK, KV, where),
        cb(4, 2 * vt * CHUNK, KV, where),
        buffer(5, shared, bf16),
        buffer(6, (2 + dt) * shared, bf16),
        buffer(7, CHUNK, f32),
        buffer(8, shared * vt, f32),
        cb(9, 1, u32, where, 4 * RECORD * count),
        cb(10, 1, u32, where, scratch(pages)),
        cb(11, 1, u32, where, scratch(pages)),
        buffer(12, max(rounds, 1) * shared * vt, f32),
        buffer(16, shared * dt, bf16),
    ]
    if at:
        cbs.append(buffer(13, shared * dt, bf16))
    common = [shared, dt, rt_tiles, mask_tiles, WINDOW, CHUNK, int(cache.local)]
    common += [part_rows, shards, count]
    io = [TILE_BYTES[KV], kv_heads]
    read = [t.buffer_address() for t in (q, r, sink, cache.k, table, parts, pages)]
    write = [t.buffer_address() for t in (cache.v, out, pages)]
    jobs = [(c, i // shards, i % shards) for i, c in enumerate(cores)]
    page = cache.group * lanes
    noc = [mesh.worker_core_from_logical_core(c) for c in cores]
    peers = [
        [v for c in noc[u * shards : (u + 1) * shards] for v in (c.x, c.y)]
        for u in range(units)
    ]
    defines = [("TILE_H", str(high))]
    defines += [("STEP", "1")] if step_rows else []
    defines += [("ROW_TILES", str(live))] if at else []
    kernels = [
        kernel(
            "attend_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            [
                *common,
                *io,
                table_rows,
                int(block),
                *accessor_args(q, r, sink, cache.k, table, parts, pages),
                *([at.sink, at.gate] if at else []),
            ],
            {c: [*read, rows, u, s, page] for c, u, s in jobs},
            defines,
        ),
        kernel(
            "attend_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            [*common, *io, *accessor_args(cache.v, out, pages)],
            {c: [*write, rows, u, s, page, *peers[u]] for c, u, s in jobs},
            defines,
        ),
        kernel(
            "attend_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, full_sync=True, fp32_cbs=[8, 12]),
            common,
            {c: [u, s] for c, u, s in jobs},
            [("MM_FIDELITY", "MathFidelity::HiFi3"), *defines],
        ),
    ]
    semaphores = [
        ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, where, 0)
        for i in range(rounds)
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
    return ttnn.generic_op(
        [q, r, sink, cache.k, cache.v, table, parts, pages, out], program
    )

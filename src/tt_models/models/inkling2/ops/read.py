"""The input of a sublayer: mix, loop message and norm in one program (kernels/read.hpp)."""

import functools
from dataclasses import dataclass

import ttnn

from tt_models.common.ops.norm import f32_bits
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

TILE = 32
TILES = 8  # width tiles per core: what dest holds
INNER = 2  # tiles of a gate's inner layer
ROUNDS = 3
MOST_JOBS = 8  # of a core: three streams of 16 tile rows on 7 groups of cores take 7


@dataclass(frozen=True)
class Message:
    """What a stream takes from the last loop pass."""

    queries: ttnn.Tensor
    query: int
    down: ttnn.Tensor
    up: ttnn.Tensor  # the forget half negated


@dataclass(frozen=True)
class Read:
    """One input: the query that mixes the sources, the message, and the weight of the norm."""

    query: int
    weight: ttnn.Tensor
    message: Message | None = None


@dataclass(frozen=True)
class _Plan:
    """The cores of a program, and what each of them does."""

    cores: ttnn.CoreRangeSet
    reader: dict[ttnn.CoreCoord, list[int]]
    writer: dict[ttnn.CoreCoord, list[int]]
    compute: dict[ttnn.CoreCoord, list[int]]


@functools.cache
def _plan(
    mesh: ttnn.MeshDevice, n: int, streams: int, tiles: int, *, tall: bool
) -> _Plan:
    """Deal the tile rows of all streams to groups of `n` cores."""
    grid = grid_cores(mesh)
    jobs = [(s, t) for s in range(streams) for t in range(tiles)]
    groups = min(len(grid) // n, len(jobs))
    plan = _Plan(core_set(grid[: groups * n]), {}, {}, {})
    for g in range(groups):
        own = jobs[g * len(jobs) // groups : (g + 1) * len(jobs) // groups]
        cores = grid[g * n : (g + 1) * n]
        at = [mesh.worker_core_from_logical_core(c) for c in cores]
        # The cached program of other pass lengths takes the same number of arguments.
        none = [(0, 0)] * ((MOST_JOBS if tall else 1) - len(own))
        flat = [v for job in own + none for v in job]
        for j, core in enumerate(cores):
            plan.reader[core] = [j * TILES, len(own), *flat]
            plan.writer[core] = [
                j,
                len(own),
                *(v for c in at for v in (c.x, c.y)),
                *flat,
            ]
            plan.compute[core] = [len(own), *(s for s, _ in own + none)]
    return plan


def read(
    sources: list[ttnn.Tensor],
    bank: list[ttnn.Tensor] | None,
    queries: ttnn.Tensor,
    reads: list[Read],
) -> list[ttnn.Tensor]:
    """Compute the inputs side by side.

    sources: `row_tiles` tensors of a step, or [1, 1, T, H] in tiles, normalized except for the last one. bank:
    normalized, or None without messages. queries [1, 1, H, 32 Q] holds query q in column 32 q. Returns tensors
    like the sources.
    """
    mesh = queries.device()
    width = queries.shape[2] // TILE
    n = width // TILES
    tensors = [*sources, *(bank or [])]
    rows = tile_rows(sources[0])
    # The kernels find all of them in the way that they find the first.
    assert all(t.memory_config() == sources[0].memory_config() for t in tensors)
    tall = rows == TILE
    sides = 2 if bank else 1
    if tall:
        outs = [
            ttnn.allocate_tensor_on_device(
                sources[0].shape,
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in reads
        ]
    else:
        outs = [row_tiles(mesh, width, rows) for _ in reads]
    plan = _plan(
        mesh, n, len(reads), sources[0].shape[2] // TILE if tall else 1, tall=tall
    )
    where, twice = plan.cores, 1 + int(tall)
    addresses: list[int] = []
    for one in reads:
        m = one.message
        extra = [m.queries, m.down, m.up] if m else [queries] * 3
        addresses += [
            queries.buffer_address(),
            one.query,
            extra[0].buffer_address(),
            m.query if m else 0,
            one.weight.buffer_address(),
            *(t.buffer_address() for t in extra[1:]),
        ]
    addresses += [t.buffer_address() for t in tensors]
    first = reads[0].message
    common = [TILES, n, len(sources), len(bank or []), rows]
    strides = [
        len(reads),
        queries.shape[3] // TILE,
        first.queries.shape[3] // TILE if first else 1,
    ]
    shapes = [first.down, first.up] if first else [queries] * 2
    gate = first.down.dtype if first else ttnn.bfloat8_b
    accessors = accessor_args(sources[0], queries, reads[0].weight, *shapes)
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    count, scalars = len(tensors), 1 + len(tensors)
    block = scalars * rows * 4

    def buffer(index: int, tiles: int, fmt: ttnn.DataType = f32) -> ttnn.CBDescriptor:
        return cb(index, tiles, fmt, where, rows=rows)

    cbs = [
        buffer(0, twice * count * TILES, bf16),
        cb(1, twice * sides * TILES, bf16, where),
        buffer(2, TILES, bf16),
        cb(5, 1, bf16, where),
        buffer(6, 1),
        buffer(7, scalars),
        buffer(8, scalars),
        buffer(9, count),
        buffer(10, TILES),
        buffer(14, 3 if bank else 1),
        buffer(16, twice * TILES, bf16),
        cb(20, 1, f32, where, ROUNDS * n * block),
        cb(21, 1, f32, where, block),
    ]
    if bank:
        cbs += [
            cb(3, 2 * TILES * INNER, gate, where),
            cb(4, 2 * TILES * INNER, gate, where),
            buffer(11, TILES),
            buffer(12, 2 * INNER),
            buffer(13, n * 2 * INNER),
            buffer(15, 2 * INNER),
            buffer(17, INNER),
            buffer(18, 2 * TILES),
            buffer(19, TILES),
        ]
    else:
        # the writer asks for its address
        cbs.append(buffer(13, 1))
    scale = [f32_bits(1 / (width * TILE)), f32_bits(1e-6)]
    kernels = [
        kernel(
            "read_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            [*common, *strides, TILE_BYTES[gate], *accessors],
            plan.reader,
        ),
        kernel(
            "read_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            [*common, *accessor_args(outs[0])],
            plan.writer,
        ),
        kernel(
            "read_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, full_sync=True),
            common,
            plan.compute,
        ),
    ]
    for one, shared in zip(
        kernels, (addresses, [t.buffer_address() for t in outs], scale), strict=True
    ):
        one.common_runtime_args = shared
    semaphores = [
        ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, where, 0)
        for i in range(ROUNDS)
    ]
    inputs = [*tensors, queries, *(r.weight for r in reads)]
    for one in reads:
        if one.message:
            inputs += [one.message.queries, one.message.down, one.message.up]
    ttnn.generic_op(
        [*inputs, *outs],
        ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs),
    )
    return outs

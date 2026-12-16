"""The input of a sublayer in a decode step: mix, loop message and norm in one program (kernels/read.hpp)."""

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


def read(
    sources: list[ttnn.Tensor],
    bank: list[ttnn.Tensor] | None,
    queries: ttnn.Tensor,
    reads: list[Read],
) -> list[ttnn.Tensor]:
    """Compute the inputs side by side.

    sources: `row_tiles` tensors, normalized except for the last one. bank: normalized, or None without
    messages. queries [1, 1, H, 32 Q] holds query q in column 32 q. Returns `row_tiles` tensors.
    """
    mesh = queries.device()
    width = queries.shape[2] // TILE
    n = width // TILES
    tensors = [*sources, *(bank or [])]
    rows = tile_rows(sources[0])
    sides = 2 if bank else 1
    cores = grid_cores(mesh, n * len(reads))
    where = core_set(cores)
    outs = [row_tiles(mesh, width, rows) for _ in reads]
    reader: dict[ttnn.CoreCoord, list[int]] = {}
    writer: dict[ttnn.CoreCoord, list[int]] = {}
    for i, (one, out) in enumerate(zip(reads, outs, strict=True)):
        own = cores[i * n : (i + 1) * n]
        noc = [mesh.worker_core_from_logical_core(c) for c in own]
        m = one.message
        extra = [m.queries, m.down, m.up] if m else [queries] * 3
        head = [
            queries.buffer_address(),
            one.query,
            extra[0].buffer_address(),
            m.query if m else 0,
            one.weight.buffer_address(),
            *(t.buffer_address() for t in extra[1:]),
            *(t.buffer_address() for t in tensors),
        ]
        for j, core in enumerate(own):
            reader[core] = [j * TILES, *head]
            writer[core] = [
                out.buffer_address(),
                j,
                *(v for c in noc for v in (c.x, c.y)),
            ]
    first = reads[0].message
    common = [TILES, n, len(sources), len(bank or []), rows]
    strides = [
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
        buffer(0, count * TILES, bf16),
        cb(1, sides * TILES, bf16, where),
        buffer(2, TILES, bf16),
        cb(5, 1, bf16, where),
        buffer(6, 1),
        buffer(7, scalars),
        buffer(8, scalars),
        buffer(9, count),
        buffer(10, TILES),
        buffer(14, 3),
        buffer(16, TILES, bf16),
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
            reader,
        ),
        kernel(
            "read_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            [*common, *accessor_args(outs[0])],
            writer,
        ),
        kernel(
            "read_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, full_sync=True),
            common,
            dict.fromkeys(cores, scale),
        ),
    ]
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

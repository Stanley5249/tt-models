"""The input of a sublayer in a decode step: mix, loop message and norm in one program (kernels/read.hpp)."""

from dataclasses import dataclass

import ttnn

from tt_models.common.ops.norm import f32_bits
from tt_models.common.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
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
    rows: int,
) -> list[ttnn.Tensor]:
    """Compute the inputs side by side.

    sources: tensors [1, 1, 32, H], normalized except for the last one. bank: normalized, or None
    without messages. All lie in L1. queries [1, 1, H, 32 Q] holds query q in column 32 q. rows: the live
    rows, at most 16. Returns tensors [1, 1, 32, H] in L1.
    """
    mesh = queries.device()
    width = queries.shape[2] // TILE
    n = width // TILES
    tensors = [*sources, *(bank or [])]
    assert all(t.memory_config() == ttnn.L1_MEMORY_CONFIG for t in tensors)
    sides = 2 if bank else 1
    cores = grid_cores(mesh, n * len(reads))
    where = core_set(cores)
    outs = [
        ttnn.allocate_tensor_on_device(
            sources[0].shape,
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            mesh,
            ttnn.L1_MEMORY_CONFIG,
        )
        for _ in reads
    ]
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
    accessors = accessor_args(sources[0], queries, reads[0].weight, *shapes)
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    count, scalars = len(tensors), 1 + len(tensors)
    block = scalars * rows * 4
    cbs = [
        cb(0, count * TILES, bf16, where),
        cb(1, sides * TILES, bf16, where),
        cb(2, TILES, bf16, where),
        cb(5, 1, bf16, where),
        cb(6, TILES, f32, where),
        cb(7, scalars, f32, where),
        cb(8, scalars, f32, where),
        cb(9, count, f32, where),
        cb(10, TILES, f32, where),
        cb(14, 3, f32, where),
        cb(16, TILES, bf16, where),
        cb(20, 1, f32, where, ROUNDS * n * block),
        cb(21, 1, f32, where, block),
    ]
    if bank:
        cbs += [
            cb(3, 2 * TILES * INNER, bf16, where),
            cb(4, 2 * TILES * INNER, bf16, where),
            cb(11, TILES, f32, where),
            cb(12, 2 * INNER, f32, where),
            cb(13, n * 2 * INNER, f32, where),
            cb(15, 2 * INNER, f32, where),
            cb(17, INNER, f32, where),
            cb(18, 2 * TILES, f32, where),
            cb(19, TILES, f32, where),
        ]
    else:
        # the writer asks for its address
        cbs.append(cb(13, 1, f32, where))
    scale = [f32_bits(1 / (width * TILE)), f32_bits(1e-6)]
    kernels = [
        kernel(
            "read_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            [*common, *strides, *accessors],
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

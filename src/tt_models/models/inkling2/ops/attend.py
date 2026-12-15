"""Relative attention, and the key/value rings it reads. Prefill and decode share both programs."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
import ttnn

from tt_models.common.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
)
from tt_models.models.inkling2.ops import kernel

TILE = 32
KV = ttnn.bfloat8_b
DRAM = ttnn.DRAM_MEMORY_CONFIG
CHUNK = 8  # key tiles per step: what dest holds
EXTENT = 1024  # distances with a learned bias, and the window of the local layers
WINDOW = (
    EXTENT // TILE + 1
)  # key tiles that the queries of one tile can reach within the extent
RECORD = 8  # words of a record in kernels/rows.hpp
MASKED = -200.0  # exp of any score plus this is zero


def distance_table(bias: torch.Tensor, *, local: bool) -> torch.Tensor:
    """The table of kernels/attend.hpp from the bias vectors [D, extent].

    Its matmul with the diagonal of r and an identity adds to the score of query row i and key column
    c of the window the bias for their distance, and a large negative number where the row must
    not read the column.
    """
    d_rel, extent = bias.shape
    inner = TILE * d_rel
    out = torch.zeros(inner + TILE, WINDOW * TILE)
    keys = torch.arange(WINDOW * TILE)
    for row in range(TILE):
        distance = (WINDOW - 1) * TILE + row - keys
        near = (distance >= 0) & (distance < extent)
        out[row * d_rel : (row + 1) * d_rel, near] = bias[:, distance[near]].float()
        hidden = ~near if local else distance < 0
        out[inner + row, hidden] = MASKED
    return transposed_tiles(out)


def transposed_tiles(x: torch.Tensor) -> torch.Tensor:
    """Transpose within every tile: the matmul that reads the keys transposes its tiles."""
    rows, cols = x.shape[0] // TILE, x.shape[1] // TILE
    tiles = x.reshape(rows, TILE, cols, TILE).permute(0, 3, 2, 1)
    return tiles.reshape(rows * TILE, cols * TILE)


@dataclass(frozen=True)
class Ring:
    """The keys and values of one visit: `slots` sequences with `tokens` positions each.

    Position p lies in row p % tokens. Both tensors are [slots, heads, tokens, dim].
    """

    k: ttnn.Tensor
    v: ttnn.Tensor
    local: bool

    @classmethod
    def allocate(
        cls,
        mesh: ttnn.MeshDevice,
        slots: int,
        heads: int,
        tokens: int,
        dim: int,
        *,
        local: bool,
    ) -> "Ring":
        """Reserve the memory. It starts with whatever the memory held."""
        shape = ttnn.Shape([slots, heads, tokens, dim])
        k, v = (
            ttnn.allocate_tensor_on_device(shape, KV, ttnn.TILE_LAYOUT, mesh, DRAM)
            for _ in range(2)
        )
        return cls(k, v, local)

    @property
    def tiles(self) -> int:
        """Tile rows per head."""
        return self.k.shape[2] // TILE


class Part(NamedTuple):
    """Rows of a pass that lie in one tile row of a sequence (see kernels/rows.hpp)."""

    slot: int
    position: int  # tile row of the sequence
    tile: int  # tile row of the pass
    first: int  # first row in that tile
    to: int  # first row in the sequence's tile
    count: int


def span(slot: int, start: int, end: int) -> list[Part]:
    """The parts of a prefill pass over positions [start, end), whose row 0 is at start // 32 * 32."""
    base = start // TILE
    return [
        Part(
            slot,
            tile,
            tile - base,
            first := max(start - tile * TILE, 0),
            first,
            min(end - tile * TILE, TILE) - first,
        )
        for tile in range(base, -(-end // TILE))
    ]


def step(positions: list[int]) -> list[Part]:
    """The parts of a decode step, where row b holds the next token of slot b. -1 marks an idle one."""
    return [
        Part(b, max(p, 0) // TILE, b // TILE, b % TILE, max(p, 0) % TILE, int(p >= 0))
        for b, p in enumerate(positions)
    ]


def parts_page(parts: list[Part]) -> torch.Tensor:
    """The records as one row-major uint32 page."""
    rows = [[*part, 0, 0] for part in parts]
    return torch.tensor(rows, dtype=torch.int32).reshape(1, 1, 1, -1)


def _split(
    work: int, cores: list[ttnn.CoreCoord]
) -> list[tuple[ttnn.CoreCoord, int, int]]:
    """(core, first unit, units) of an even split."""
    n = min(work, len(cores))
    ends = [work * (i + 1) // n for i in range(n)]
    return [(c, a, b - a) for c, a, b in zip(cores, [0, *ends], ends, strict=False)]


def store(ring: Ring, k: ttnn.Tensor, v: ttnn.Tensor, parts: ttnn.Tensor) -> None:
    """Write the keys and values [1, heads, T, dim] of a pass. parts: a `parts_page` on the device."""
    cores = grid_cores(k.device())
    heads, rows, dt = k.shape[1], k.shape[2] // TILE, k.shape[3] // TILE
    count = parts.shape[3] // RECORD
    split = _split(heads * count, cores)
    where = core_set(c for c, _, _ in split)
    size = TILE_BYTES[KV]
    kernels = []
    tensors = [
        (k, ring.k, ttnn.ReaderConfigDescriptor()),
        (v, ring.v, ttnn.WriterConfigDescriptor()),
    ]
    for i, (source, cache, config) in enumerate(tensors):
        ct = [size, dt, ring.tiles, i, 2 + i, count, heads]
        ct += accessor_args(source, cache, parts)
        head = [t.buffer_address() for t in (source, cache, parts)]
        rt = {c: [*head, rows, first, n] for c, first, n in split}
        kernels.append(kernel("store.cpp", where, config, ct, rt))
    cbs = [cb(i, 2 * dt, KV, where) for i in range(2)]
    cbs += [cb(2 + i, 1, ttnn.uint32, where, 4 * RECORD * count) for i in range(2)]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.generic_op([k, v, parts, ring.k, ring.v], program)


def attend(
    q: ttnn.Tensor,
    r: ttnn.Tensor,
    sink: ttnn.Tensor,
    ring: Ring,
    table: ttnn.Tensor,
    ones: ttnn.Tensor,
    parts: ttnn.Tensor,
    *,
    single: bool = False,
) -> ttnn.Tensor:
    """Attend from the rows of a pass, whose keys and values are in the ring already.

    q [1, heads, T, dim] holds the queries times dim^-0.5, r [1, heads, T, 32] their 16 coefficients
    of the distance bias, and sink [1, heads, T, 32] the sink in its first column. ones: a tile of
    ones in the format of the ring. parts: a `parts_page`. single: no part has more than one row. Returns [1, heads, T, dim], whose rows
    outside the parts are undefined.
    """
    mesh = q.device()
    cores = grid_cores(mesh)
    heads, rows, dt = q.shape[1], q.shape[2] // TILE, q.shape[3] // TILE
    kv_heads = ring.k.shape[1]
    shared = heads // kv_heads
    count = parts.shape[3] // RECORD
    rt_tiles = 1 if single else table.shape[2] // TILE - 1
    near_in, vt = rt_tiles + 1, dt + 1
    out = ttnn.allocate_tensor_on_device(
        q.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, DRAM
    )
    split = _split(kv_heads * count, cores)
    where = core_set(c for c, _, _ in split)
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [
        cb(0, shared * dt, bf16, where),
        cb(1, shared * near_in, bf16, where),
        cb(2, near_in * WINDOW, KV, where),
        cb(3, 2 * dt * CHUNK, KV, where),
        cb(4, 2 * vt * CHUNK, KV, where),
        cb(5, shared, bf16, where),
        cb(6, (2 + dt) * shared, bf16, where),
        cb(7, CHUNK, f32, where),
        cb(8, shared * vt, f32, where),
        cb(9, 1, ttnn.uint32, where, 4 * RECORD * count),
        cb(16, 2 * dt, bf16, where),
    ]
    common = [shared, dt, rt_tiles, WINDOW, CHUNK, int(ring.local), int(single)]
    cache = [ring.tiles, TILE_BYTES[KV], count, kv_heads]
    read = [t.buffer_address() for t in (q, r, sink, ring.k, table, parts)]
    write = [t.buffer_address() for t in (ring.v, ones, out)]
    kernels = [
        kernel(
            "attend_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            [*common, *cache, *accessor_args(q, r, sink, ring.k, table, parts)],
            {c: [*read, rows, u, n] for c, u, n in split},
        ),
        kernel(
            "attend_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            [*common, *cache, *accessor_args(ring.v, ones, out)],
            {c: [*write, rows, u, n] for c, u, n in split},
        ),
        kernel(
            "attend_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, full_sync=True, fp32_cbs=[8]),
            [*common, count],
            {c: [u, n] for c, u, n in split},
            [("MM_FIDELITY", "MathFidelity::HiFi3")],
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op(
        [q, r, sink, ring.k, ring.v, table, ones, parts, out], program
    )

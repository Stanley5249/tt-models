"""Relative attention of a prefill pass, and the key/value rings it reads."""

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

    def first_page(self, slot: int) -> int:
        """The first tile of a sequence."""
        return slot * self.k.shape[1] * self.tiles * (self.k.shape[3] // TILE)


def _split(
    work: int, cores: list[ttnn.CoreCoord]
) -> list[tuple[ttnn.CoreCoord, int, int]]:
    """(core, first unit, units) of an even split."""
    n = min(work, len(cores))
    ends = [work * (i + 1) // n for i in range(n)]
    return [(c, a, b - a) for c, a, b in zip(cores, [0, *ends], ends, strict=False)]


def store(ring: Ring, k: ttnn.Tensor, v: ttnn.Tensor, slot: int, position: int) -> None:
    """Write the keys and values [1, heads, T, dim] of positions from `position` on, a multiple of 32."""
    assert position % TILE == 0
    cores = grid_cores(k.device())
    rows, dt = k.shape[2] // TILE, k.shape[3] // TILE
    assert rows <= ring.tiles
    parts = _split(k.shape[1] * rows, cores)
    where = core_set(c for c, _, _ in parts)
    size = TILE_BYTES[KV]
    kernels = []
    tensors = [
        (k, ring.k, ttnn.ReaderConfigDescriptor()),
        (v, ring.v, ttnn.WriterConfigDescriptor()),
    ]
    for i, (source, cache, config) in enumerate(tensors):
        ct = [size, dt, ring.tiles, i, *accessor_args(source, cache)]
        head = [source.buffer_address(), cache.buffer_address(), ring.first_page(slot)]
        rt = {c: [*head, position // TILE, rows, first, n] for c, first, n in parts}
        kernels.append(kernel("store.cpp", where, config, ct, rt))
    cbs = [cb(i, dt, KV, where) for i in range(2)]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.generic_op([k, v, ring.k, ring.v], program)


def attend(
    q: ttnn.Tensor,
    r: ttnn.Tensor,
    sink: ttnn.Tensor,
    ring: Ring,
    table: ttnn.Tensor,
    ones: ttnn.Tensor,
    slot: int,
    position: int,
) -> ttnn.Tensor:
    """Attend from the rows of a pass, whose keys and values are in the ring already.

    q [1, heads, T, dim] holds the queries times dim^-0.5, r [1, heads, T, 32] their 16 coefficients
    of the distance bias, and sink [1, heads, T, 32] the sink in its first column. ones: a tile of
    ones in the format of the ring. Returns [1, heads, T, dim].
    """
    mesh = q.device()
    cores = grid_cores(mesh)
    heads, rows, dt = q.shape[1], q.shape[2] // TILE, q.shape[3] // TILE
    kv_heads = ring.k.shape[1]
    shared = heads // kv_heads
    rt_tiles = table.shape[2] // TILE - 1
    near_in, vt = rt_tiles + 1, dt + 1
    out = ttnn.allocate_tensor_on_device(
        q.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, DRAM
    )
    parts = _split(kv_heads * rows, cores)
    where = core_set(c for c, _, _ in parts)
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [
        cb(0, shared * dt, bf16, where),
        cb(1, shared * near_in, bf16, where),
        cb(2, near_in * WINDOW, KV, where),
        cb(3, 2 * dt * CHUNK, KV, where),
        cb(4, 2 * vt * CHUNK, KV, where),
        cb(5, shared, bf16, where),
        cb(6, 2 * shared, bf16, where),
        cb(7, CHUNK, f32, where),
        cb(8, shared * vt, f32, where),
        cb(16, 2 * dt, bf16, where),
    ]
    common = [shared, dt, rt_tiles, WINDOW, CHUNK, int(ring.local)]
    cache = [ring.tiles, TILE_BYTES[KV]]
    at, first_page = position // TILE, ring.first_page(slot)
    read = [t.buffer_address() for t in (q, r, sink, ring.k, table)]
    write = [t.buffer_address() for t in (ring.v, ones, out)]
    kernels = [
        kernel(
            "attend_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            [*common, *cache, *accessor_args(q, r, sink, ring.k, table)],
            {c: [*read, first_page, at, rows, heads, u, n] for c, u, n in parts},
        ),
        kernel(
            "attend_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            [*common, *cache, *accessor_args(ring.v, ones, out)],
            {c: [*write, first_page, at, rows, u, n] for c, u, n in parts},
        ),
        kernel(
            "attend_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, full_sync=True, fp32_cbs=[8]),
            common,
            {c: [at, rows, u, n] for c, u, n in parts},
            [("MM_FIDELITY", "MathFidelity::HiFi3")],
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([q, r, sink, ring.k, ring.v, table, ones, out], program)

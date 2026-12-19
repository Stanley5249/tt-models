"""The input of a sublayer: mix, loop message and norm in one program (kernels/read.hpp).

`read` runs it alone. In a step, `Reads` runs next to the program that takes its output: that program then loads its
weights meanwhile.
"""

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
    sends: int  # how many cores have written a part of an output
    reader: dict[ttnn.CoreCoord, list[int]]
    writer: dict[ttnn.CoreCoord, list[int]]
    compute: dict[ttnn.CoreCoord, list[int]]


@functools.cache
def _plan(
    mesh: ttnn.MeshDevice,
    n: int,
    streams: int,
    tiles: int,
    grid: tuple[tuple[int, int], ...] | None,
    *,
    tall: bool,
) -> _Plan:
    """Deal the tile rows of all streams to groups of `n` cores."""
    cores = [ttnn.CoreCoord(*c) for c in grid] if grid else grid_cores(mesh)
    jobs = [(s, t) for s in range(streams) for t in range(tiles)]
    groups = min(len(cores) // n, len(jobs))
    plan = _Plan(core_set(cores[: groups * n]), n * len(jobs), {}, {}, {})
    most = MOST_JOBS if tall else -(-len(jobs) // groups)
    for g in range(groups):
        own = jobs[g * len(jobs) // groups : (g + 1) * len(jobs) // groups]
        group = cores[g * n : (g + 1) * n]
        at = [mesh.worker_core_from_logical_core(c) for c in group]
        # The cached program of other pass lengths takes the same number of arguments.
        none = [(0, 0)] * (most - len(own))
        flat = [v for job in own + none for v in job]
        for j, core in enumerate(group):
            plan.reader[core] = [j * TILES, len(own), *flat]
            plan.writer[core] = [
                j,
                len(own),
                *(v for c in at for v in (c.x, c.y)),
                *flat,
            ]
            plan.compute[core] = [len(own), *(s for s, _ in own + none)]
    return plan


class Reads:
    """Inputs that are computed side by side, as part of a program."""

    def __init__(
        self,
        sources: list[ttnn.Tensor],
        bank: list[ttnn.Tensor] | None,
        queries: ttnn.Tensor,
        reads: list[Read],
        cores: list[list[ttnn.CoreCoord]] | None = None,
        first_semaphore: int = 0,
    ) -> None:
        """See `read` for the tensors. cores: where to run on every chip, by default anywhere.

        The program takes `ROUNDS` semaphores from `first_semaphore` on.
        """
        self.sources, self.bank = sources, bank or []
        self.queries, self.reads = queries, reads
        self.semaphore = first_semaphore
        self.mesh = mesh = queries.device()
        width = queries.shape[2] // TILE
        self.n = width // TILES
        self.width = width
        self.rows = rows = tile_rows(sources[0])
        self.tall = tall = rows == TILE
        # The kernels find all of them in the way that they find the first.
        memory = sources[0].memory_config()
        assert all(t.memory_config() == memory for t in [*sources, *self.bank])
        if tall:
            self.outs = [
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
            self.outs = [row_tiles(mesh, width, rows) for _ in reads]
        grids = [tuple((c.x, c.y) for c in chip) for chip in cores or []]
        self.plans = [
            _plan(
                mesh,
                self.n,
                len(reads),
                sources[0].shape[2] // TILE if tall else 1,
                grid,
                tall=tall,
            )
            for grid in grids or [None]
        ]

    def io(self) -> list[ttnn.Tensor]:
        """What the program reads. `outs` are its outputs."""
        out = [*self.sources, *self.bank, self.queries, *(r.weight for r in self.reads)]
        for one in self.reads:
            if one.message:
                out += [one.message.queries, one.message.down, one.message.up]
        return out

    def cores(self, chip: int) -> ttnn.CoreRangeSet:
        """Where it runs."""
        return self.plans[chip].cores

    def sends(self) -> int:
        """How often the semaphore of `kernels` is incremented."""
        return self.plans[0].sends

    def semaphores(self, chip: int = 0) -> list[ttnn.SemaphoreDescriptor]:
        """One per round."""
        return [
            ttnn.SemaphoreDescriptor(
                self.semaphore + i, ttnn.CoreType.WORKER, self.cores(chip), 0
            )
            for i in range(ROUNDS)
        ]

    def _gate(self) -> ttnn.DataType:
        first = self.reads[0].message
        return first.down.dtype if first else ttnn.bfloat8_b

    def buffers(self, chip: int = 0) -> list[ttnn.CBDescriptor]:
        """The circular buffers."""
        where, twice, rows = self.cores(chip), 1 + int(self.tall), self.rows
        bf16, f32, gate = ttnn.bfloat16, ttnn.float32, self._gate()
        n, count = self.n, len(self.sources) + len(self.bank)
        scalars = 1 + count
        block = scalars * rows * 4

        def buffer(
            index: int, tiles: int, fmt: ttnn.DataType = f32
        ) -> ttnn.CBDescriptor:
            return cb(index, tiles, fmt, where, rows=rows)

        sides = 2 if self.bank else 1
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
            buffer(14, 3 if self.bank else 1),
            buffer(16, twice * TILES, bf16),
            cb(20, 1, f32, where, ROUNDS * n * block),
            cb(21, 1, f32, where, block),
        ]
        if not self.bank:
            # the writer asks for its address
            return [*cbs, buffer(13, 1)]
        return [
            *cbs,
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

    def kernels(
        self,
        chip: int = 0,
        signal: tuple[int, list[ttnn.CoreCoord]] | None = None,
    ) -> list[ttnn.KernelDescriptor]:
        """The kernels. signal: a semaphore, which each of them increments on these cores after it has written."""
        addresses: list[int] = []
        for one in self.reads:
            m = one.message
            extra = [m.queries, m.down, m.up] if m else [self.queries] * 3
            addresses += [
                self.queries.buffer_address(),
                one.query,
                extra[0].buffer_address(),
                m.query if m else 0,
                one.weight.buffer_address(),
                *(t.buffer_address() for t in extra[1:]),
            ]
        addresses += [t.buffer_address() for t in [*self.sources, *self.bank]]
        first, plan = self.reads[0].message, self.plans[chip]
        where = plan.cores
        common = [TILES, self.n, len(self.sources), len(self.bank), self.rows]
        strides = [
            len(self.reads),
            self.queries.shape[3] // TILE,
            first.queries.shape[3] // TILE if first else 1,
        ]
        shapes = [first.down, first.up] if first else [self.queries] * 2
        accessors = accessor_args(
            self.sources[0], self.queries, self.reads[0].weight, *shapes
        )
        outs = [t.buffer_address() for t in self.outs]
        defines = [("FIRST_SEMAPHORE", str(self.semaphore))]
        told: list[tuple[str, str]] = []
        if signal:
            told = [("SIGNAL", str(signal[0])), ("SIGNALED", str(len(signal[1])))]
            at = [self.mesh.worker_core_from_logical_core(c) for c in signal[1]]
            outs += [v for c in at for v in (c.x, c.y)]
        kernels = [
            kernel(
                "read_reader.cpp",
                where,
                ttnn.ReaderConfigDescriptor(),
                [*common, *strides, TILE_BYTES[self._gate()], *accessors],
                plan.reader,
                defines,
            ),
            kernel(
                "read_writer.cpp",
                where,
                ttnn.WriterConfigDescriptor(),
                [*common, len(self.reads), *accessor_args(self.outs[0])],
                plan.writer,
                defines + told,
            ),
            kernel(
                "read_compute.cpp",
                where,
                compute_config(ttnn.MathFidelity.HiFi3, full_sync=True),
                common,
                plan.compute,
            ),
        ]
        scale = [f32_bits(1 / (self.width * TILE)), f32_bits(1e-6)]
        for one, shared in zip(kernels, (addresses, outs, scale), strict=True):
            one.common_runtime_args = shared
        return kernels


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
    own = Reads(sources, bank, queries, reads)
    ttnn.generic_op(
        [*own.io(), *own.outs],
        ttnn.ProgramDescriptor(
            kernels=own.kernels(), semaphores=own.semaphores(), cbs=own.buffers()
        ),
    )
    return own.outs

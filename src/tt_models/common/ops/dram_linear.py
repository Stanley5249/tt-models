"""Linear projection of one row of tiles with weights streamed from DRAM.

The weight matrix [K, N] is cut into blocks of `cols` output column tiles. Block b
is one contiguous shard of K * cols tiles in DRAM bank b % banks and belongs to
worker b % stride next to that bank. A hub core multicasts the input to the whole
grid while the workers already stream their first blocks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import torch
import ttnn

from tt_models.common.ops.companion import kept
from tt_models.common.ops.exchange import Exchange
from tt_models.common.ops.norm import f32_bits
from tt_models.common.ops.prefetch import SLOT
from tt_models.common.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    compute_config,
    core_set,
    kernel,
    on_hub,
    row_tiles,
    tile_bytes,
    tile_rows,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from tt_models.common.device import WeightLoader
    from tt_models.common.ops.companion import Companion
    from tt_models.common.ops.placement import Placement, Workers
    from tt_models.common.ops.prefetch import Fetch, Prefetcher
    from tt_models.common.ops.tail import Tail


TILE = 32
SEM_MADE = 4  # on the hub: what `maker` has written


def linear_blocks(weights: list[torch.Tensor], cols: int) -> torch.Tensor:
    """[chips, 1, blocks * 32, K * cols] from one [K, N] matrix per chip. Padding columns are zero."""
    out = []
    for w in weights:
        k_t, n_t = w.shape[0] // TILE, -(-w.shape[1] // TILE)
        blocks = -(-n_t // cols)
        full = torch.zeros(k_t * TILE, blocks * cols * TILE, dtype=w.dtype)
        full[:, : w.shape[1]] = w
        t = full.reshape(k_t, TILE, blocks, cols, TILE).permute(2, 1, 0, 3, 4)
        out.append(t.reshape(1, blocks * TILE, k_t * cols * TILE))
    return torch.stack(out)


# Every streamed linear multiplies at HiFi2.
MM_FIDELITY = ("MM_FIDELITY", "MathFidelity::HiFi2")


class DramLinear:
    CB_X, CB_W, CB_ACC, CB_OUT = 0, 1, 7, 16

    def __init__(
        self,
        place: Placement,
        k: int,
        n: int,
        cols: int,
        dtype: ttnn.DataType,
        out_dtype: ttnn.DataType = ttnn.bfloat16,
        exchange: bool = False,
        uses: list[int] | None = None,
    ):
        """exchange: the output is a partial sum, and the program adds the other chip's partial. uses: the
        number of the input that each block multiplies, if calls pass several."""
        self.place = place
        self.k_t, self.n_t = k // TILE, -(-n // TILE)
        self.n = n
        self.cols = cols
        self.dtype = dtype
        self.out_dtype = out_dtype
        self.exchange = exchange
        self.blocks = -(-self.n_t // cols)
        self.uses = uses
        assert uses is None or len(uses) == self.blocks <= place.stride
        assert not exchange or self.blocks <= place.stride
        self.block_tiles = self.k_t * cols
        # K rows per read; a block that is alone on its worker still streams in pieces.
        self.chunk = next(c for c in (22, 16, 11, 8, 4, 2, 1) if self.k_t % c == 0)

    def __reduce__(self) -> tuple[type[DramLinear], tuple[object, ...]]:
        """Build it again from its arguments, so that a replay of a saved call runs the current `__init__`."""
        args = (self.place, self.k_t * TILE, self.n, self.cols, self.dtype)
        return DramLinear, (*args, self.out_dtype, self.exchange, self.uses)

    def upload(
        self, loader: WeightLoader, name: str, chips: Callable[[], list[torch.Tensor]]
    ) -> ttnn.Tensor:
        """The weight as this program streams it, from each chip's [K, N] matrix, which
        `chips` builds only when the weight cache misses `name`."""
        return loader.put(
            name,
            lambda: linear_blocks(chips(), self.cols),
            self.dtype,
            shard_dim=0,
            memory_config=self.place.shard_memory_config(self.block_tiles),
        )

    def prefetch(self, weight: ttnn.Tensor, prefetcher: Prefetcher):
        """Plan the weight for a prefetched call."""
        assert SLOT % self.cols == 0
        # A worker's blocks start on slots of their own, so it may stream more than one.
        assert not self.exchange or self.blocks <= self.place.stride
        return prefetcher.add(weight, self.block_tiles, self.blocks)

    @overload
    def __call__(
        self,
        x: ttnn.Tensor | list[ttnn.Tensor],
        weight: ttnn.Tensor,
        tail: None = None,
        fetch: Fetch | None = None,
        maker: Companion | None = None,
    ) -> ttnn.Tensor: ...

    @overload
    def __call__(
        self,
        x: ttnn.Tensor,
        weight: ttnn.Tensor,
        tail: Tail,
        fetch: Fetch | None = None,
    ) -> list[ttnn.Tensor]: ...

    def __call__(
        self,
        x: ttnn.Tensor | list[ttnn.Tensor],
        weight: ttnn.Tensor,
        tail: Tail | None = None,
        fetch: Fetch | None = None,
        maker: Companion | None = None,
    ):
        """x: `row_tiles` tensor of K / 32 columns, or one per number in `uses` -> `row_tiles` tensor of N / 32 columns.

        With a tail (needs `exchange`), the list of its outputs; without one, an `exchange` output is
        the sum of both chips' partials. With `fetch` the weights come from
        the prefetcher. maker: computes x in this program, on the cores that `beside` gives.
        """
        xs = x if isinstance(x, list) else [x]
        mesh, rows = self.place.mesh, tile_rows(xs[0])
        assert tail is None or self.exchange
        if tail is not None:
            outs = tail.allocate(self.place, self.n_t, rows)
        else:
            outs = [
                row_tiles(mesh, self.n_t, rows, self.out_dtype, ttnn.L1_MEMORY_CONFIG)
            ]
        io = [*xs, weight] + (tail.io() if tail else []) + outs
        if fetch:
            io.insert(len(xs) + 1, fetch[1].ring)
        if maker:
            assert not self.exchange
            io = [*maker.io(), *io]
        self.place.run(
            io,
            lambda chip, w, hub: self._program(
                xs, weight, tail, fetch, maker, outs, chip, w, hub
            ),
        )
        return outs if tail else outs[0]

    def beside(self) -> list[list[ttnn.CoreCoord]]:
        """The cores of every chip on which a `maker` may run."""
        return [
            self.place.unused([c for _, _, c in workers[: self.blocks]])
            for workers, _ in self.place.chips
        ]

    def _linear_args(
        self, rows: int, chunk: int, gate: list[int] | None = None
    ) -> list[int]:
        """Compile-time arguments in the order of linear_common.hpp."""
        return [
            self.k_t,
            self.n_t,
            self.cols,
            chunk,
            self.place.banks,
            self.place.stride,
            TILE_BYTES[self.dtype],
            tile_bytes(self.out_dtype, rows),
            int(gate is not None),
            *(gate or [0, 0]),
        ]

    def _program(
        self,
        xs: list[ttnn.Tensor],
        weight: ttnn.Tensor,
        tail: Tail | None,
        fetch: Fetch | None,
        maker: Companion | None,
        outs: list[ttnn.Tensor],
        chip: int,
        workers: Workers,
        hub_core: ttnn.CoreCoord,
    ):
        place, out = self.place, outs[0]
        hub = place.noc(hub_core)
        x = xs[0]
        rows = tile_rows(x)
        active = workers[: min(self.blocks, len(workers))]
        work_set = core_set([c for _, _, c in active])
        everywhere = place.everywhere
        first: list[ttnn.CBDescriptor] = []
        if maker:
            everywhere = core_set([*(c for _, _, c in active), hub_core])
            size = len(xs) * self.k_t * tile_bytes(ttnn.bfloat16, rows)
            first = kept(place, maker.cores(chip), size)
        depth = 2 if self.blocks <= place.stride else 3
        w_tiles = min(depth * self.block_tiles, max(self.block_tiles, 900))
        w_tiles -= w_tiles % self.block_tiles
        cbs = [
            *first,
            cb(self.CB_X, len(xs) * self.k_t, ttnn.bfloat16, everywhere, rows=rows),
            fetch[1].buffer(self.CB_W)
            if fetch
            else cb(self.CB_W, w_tiles, self.dtype, everywhere),
            cb(self.CB_OUT, 4 * self.cols, self.out_dtype, everywhere, rows=rows),
        ]
        sems = place.semaphores(0)
        if maker:
            cbs += maker.buffers(chip)
            sems += [*maker.semaphores(chip), *place.semaphores(SEM_MADE)]
        fp32_cbs: list[int] = []
        ex = None
        if self.exchange:
            ex = Exchange(place, self.blocks, self.cols, rows)
            cbs += ex.buffers() + [
                cb(self.CB_ACC, self.cols, ttnn.float32, work_set, rows=rows)
            ]
            sems += ex.semaphores()
            fp32_cbs = [self.CB_ACC, 11]
        defines = (
            (ex.defines() if ex else [])
            + [
                MM_FIDELITY,
                ("TILE_H", str(rows)),
            ]
            + on_hub(x)
        )
        if fetch:
            defines.append(("PREFETCHED", "1"))
        uses = self.uses if len(xs) > 1 else None
        if uses:
            assert tail is None
            defines.append(("INPUTS", str(len(xs))))
        tail_ct: list[int] = []
        tail_rt: list[int] = []
        if tail is not None:
            cbs = tail.buffers(place, self.blocks, self.cols, rows) + cbs
            sems += tail.semaphores(place)
            defines += tail.defines()
            tail_ct, tail_rt = tail.accessors(out), tail.writer_args(outs)
        program = ttnn.ProgramDescriptor(kernels=[], semaphores=sems, cbs=cbs)
        chunk = SLOT // self.cols if fetch else 4 if maker else self.chunk
        common = self._linear_args(rows, chunk, ex.gateway_args(chip) if ex else None)
        reader_rt: dict[ttnn.CoreCoord, list[int]] = {}
        writer_rt: dict[ttnn.CoreCoord, list[int]] = {}
        compute_rt: dict[ttnn.CoreCoord, list[int]] = {}
        for q, (bank, _, core) in enumerate(active):
            count = len(range(q, self.blocks, place.stride))
            reader_rt[core] = [weight.buffer_address(), bank, q, count]
            first_tile = 0
            if fetch:
                item, prefetcher = fetch
                reader_rt[core] = [item.slots[q]]
                reader_rt[core] += prefetcher.reader_args(item, chip, q)
                first_tile = item.first[q] % prefetcher.slots * SLOT
            writer_rt[core] = [out.buffer_address(), q, count] + tail_rt
            compute_rt[core] = [
                count,
                f32_bits(tail.scalar if tail else 1.0),
                first_tile,
            ]
            if uses:
                writer_rt[core].append(uses[q])
                compute_rt[core].append(uses[q])
        hub_ct = common + place.mcast_args() + accessor_args(x)
        told = (
            [("X_SEM", str(SEM_MADE)), ("X_COUNT", str(maker.sends()))] if maker else []
        )
        kernels = place.stream_kernels(
            active,
            "ring_reader.cpp" if fetch else "linear_reader.cpp",
            "linear_writer.cpp",
            common,
            common + accessor_args(out) + [hub.x, hub.y] + tail_ct,
            reader_rt,
            writer_rt,
            defines,
        ) + [
            kernel(
                "linear_compute.cpp",
                work_set,
                compute_config(
                    ttnn.MathFidelity.HiFi3,
                    full_sync=True,
                    fp32_cbs=fp32_cbs,
                ),
                common,
                compute_rt,
                defines,
            ),
            kernel(
                "linear_hub.cpp",
                core_set([hub_core]),
                ttnn.WriterConfigDescriptor(),
                hub_ct,
                {hub_core: [one.buffer_address() for one in xs]},
                defines + told,
            ),
        ]
        if maker:
            kernels += maker.kernels(chip, (SEM_MADE, [hub_core]))
        if tail is not None:
            kernels.append(tail.hub_kernel(hub_core, self.blocks, self.n, rows))
        if ex:
            kernels += ex.kernels(program, chip)
        program.kernels = kernels
        return program

"""Gated feed-forward (routed experts, or one dense MLP) as a single program.

Each expert is y = (w * gelu_tanh(x @ gate) * (x @ up)) @ down with an intermediate
dimension of `i_t` tiles on this chip. The weights are stored for streaming:

    gate/up unit (e, c)   [H_T, 2] tiles: column c of gate_proj and of up_proj, interleaved
    down block (e, q)     [I_T, 4] tiles: output columns 4q .. 4q + 3 of down_proj

Every unit or block is one contiguous shard in one DRAM bank. Each bank has
`per_bank` worker cores next to it, so weights arrive in long bursts at the
cores that use them. The program runs in four stages, pipelined per batch of
experts:

    1. a hub core multicasts x to the whole grid
    2. workers compute the intermediates h(e, c) of the gate/up units of their bank
    3. the hub gathers the h tiles and multicasts them to the whole grid
    4. worker q computes output columns 4q .. 4q + 3 from all h and its down blocks

The dense MLP is the special case of one always-selected expert.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import ttnn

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
    tile_rows,
)

if TYPE_CHECKING:
    from tt_models.common.ops.guess import ExpertGuess
    from tt_models.common.ops.placement import Placement, Workers
    from tt_models.common.ops.prefetch import Item, Prefetcher
    from tt_models.common.ops.router import DecodeRouter
    from tt_models.common.ops.tail import Tail


TILE = 32
DOWN_COLS = 4
EARLY_BLOCKS = 5  # down blocks that the MLP's program reads for the experts (`Early`)


@dataclass(frozen=True)
class Early:
    """Down blocks of the first batch of routed experts, read by the program before theirs.

    `FeedForwardOp.early` allocates `blocks`, which the experts' program uses as its buffer.
    """

    experts: FeedForwardOp
    down: ttnn.Tensor
    blocks: ttnn.Tensor

    def defines(self) -> list[tuple[str, str]]:
        block = self.experts.d_tiles * TILE_BYTES[self.experts.dtype]
        return [
            ("EARLY_E", str(self.experts.experts)),
            ("EARLY_BLOCKS", str(EARLY_BLOCKS)),
            ("EARLY_BYTES", str(block)),
        ]


def _tiles(m: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """[E, rows*32, cols*32] -> [E, rows, cols, 32, 32]"""
    E = m.shape[0]
    return m.reshape(E, rows, TILE, cols, TILE).permute(0, 1, 3, 2, 4)


def _tile_rows(t: torch.Tensor) -> torch.Tensor:
    """[N, M, 32, 32] tiles -> [1, N*32, M*32] matrix whose tile row n is the tiles (n, 0..M-1)."""
    n, m = t.shape[:2]
    return t.permute(0, 2, 1, 3).reshape(1, n * TILE, m * TILE)


def gate_up_units(gate_up: torch.Tensor, tp: int) -> torch.Tensor:
    """[tp, 1, E * I_T * 32, 2 * H] from [E, 2I, H] with the gate rows first (the HF layout)."""
    E, two_i, H = gate_up.shape
    inter = two_i // 2
    n = inter // tp
    h_t, i_t = H // TILE, n // TILE
    chips = []
    for c in range(tp):
        cols = [
            _tiles(half[:, c * n : (c + 1) * n].transpose(1, 2), h_t, i_t)
            for half in (gate_up[:, :inter], gate_up[:, inter:])
        ]
        t = torch.stack(cols, dim=3)  # [E, h, i, 2, 32, 32]
        t = t.permute(0, 2, 1, 3, 4, 5).reshape(E * i_t, 2 * h_t, TILE, TILE)
        chips.append(_tile_rows(t))
    return torch.stack(chips)


def down_blocks(down: torch.Tensor, tp: int, stride: int) -> torch.Tensor:
    """[tp, 1, E * stride * 32, I_T * 4 * 32] from [E, H, I]; block slots beyond H/128 stay zero."""
    E, H, inter = down.shape
    n = inter // tp
    h_t, i_t = H // TILE, n // TILE
    blocks = h_t // DOWN_COLS
    chips = []
    for c in range(tp):
        t = _tiles(down[..., c * n : (c + 1) * n].transpose(1, 2), i_t, h_t)
        t = t.reshape(E, i_t, blocks, DOWN_COLS, TILE, TILE).permute(0, 2, 1, 3, 4, 5)
        t = t.reshape(E, blocks, i_t * DOWN_COLS, TILE, TILE)
        pad = torch.zeros(E, stride - blocks, *t.shape[2:], dtype=t.dtype)
        t = torch.cat([t, pad], dim=1).reshape(E * stride, i_t * DOWN_COLS, TILE, TILE)
        chips.append(_tile_rows(t))
    return torch.stack(chips)


class FeedForwardOp:
    CB_X, CB_GU, CB_RW, CB_CTL, CB_H, CB_HM, CB_D, CB_ACC, CB_ROUTE, CB_LIST = range(10)
    CB_OUT = 16
    SEM_X, SEM_CNT, SEM_H, SEM_ACK = range(4)

    def __init__(
        self,
        place: Placement,
        hidden: int,
        inter_local: int,
        experts: int,
        weight_dtype: ttnn.DataType,
        fidelity: ttnn.MathFidelity,
        batch: int = 8,
        routed: bool = True,
        silu: bool = False,
        compact_down: bool = False,
        listed: int | None = None,
        tilt: bool = False,
    ):
        """listed: column of the routing rows from which a token's row lists its selected experts:
        their number, then their ids (see `DecodeRouter`). tilt: in a bank where only one worker
        reads down blocks, the other reads two gate/up units of three (see ff_common.hpp)."""
        self.place = place
        self.listed = listed
        self.tilt = tilt
        self.h_t = hidden // TILE
        self.i_t = inter_local // TILE
        self.experts = experts
        self.batch = batch
        self.routed = routed
        self.silu = silu
        self.fidelity = fidelity
        self.dtype = weight_dtype
        self.stride = place.stride
        self.down_workers = self.h_t // DOWN_COLS
        self.down_stride = self.down_workers if compact_down else self.stride
        assert self.h_t % DOWN_COLS == 0
        assert self.down_workers <= self.stride
        self.gu_tiles = 2 * self.h_t
        self.d_tiles = self.i_t * DOWN_COLS

    def _batch(self, rows: int) -> int:
        """Experts per pass; full tiles of rows take half, which leaves L1 to the prefetcher's rings."""
        return self.batch if rows < 32 or not self.routed else self.batch // 2

    def early(self, down: ttnn.Tensor, rows: int) -> Early | None:
        """Room in the L1 of every worker for the down blocks of the first batch, where that helps.

        With fewer rows the MLP's exchange loses as much as the experts gain, and with more rows the
        first blocks are a small part of the reads.
        """
        if not 4 <= rows <= 8:
            return None
        tiles = self._batch(rows) * self.d_tiles
        place = self.place
        spec = ttnn.ShardSpec(
            place.everywhere, [TILE, tiles * TILE], ttnn.ShardOrientation.ROW_MAJOR
        )
        blocks = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, place.grid.x * place.grid.y * TILE, tiles * TILE]),
            self.dtype,
            ttnn.TILE_LAYOUT,
            place.mesh,
            ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec
            ),
        )
        return Early(self, down, blocks)

    def _list_bytes(self) -> int:
        """The page of the selected experts: their number, then their ids (two bytes above 256)."""
        size = 2 if self.experts > 256 else 1
        return max(256, -(-(self.experts + 1) * size // 32) * 32)

    def __call__(
        self,
        x: ttnn.Tensor,
        routing: ttnn.Tensor | None,
        gate_up: ttnn.Tensor,
        down: ttnn.Tensor,
        tail: Tail | None = None,
        router: DecodeRouter | None = None,
        fetch: tuple[Prefetcher, Item, Item] | None = None,
        claim: Prefetcher | None = None,
        ahead: Early | None = None,
        early: Early | None = None,
        guess: ExpertGuess | None = None,
    ):
        """x: one `row_tiles` tile row of tokens. routing [1, 1, >= T, E] bf16 ROW_MAJOR (zeros
        where not selected) or None.

        Returns the sum of both chips' outputs, a `row_tiles` tensor like x, or with a tail the list
        of the tail's outputs. A `DecodeRouter` runs next to the program, on idle cores. fetch:
        (prefetcher, item of gate_up, item of down). claim: the `Prefetcher` that must not read
        while the workers do. ahead: the experts whose first down blocks this program reads while its
        own weights come from the prefetcher, as soon as `router` has chosen them. early: the same
        for the experts' program, which finds the blocks in place. guess: holds the units of guessed
        experts for the experts' program, which reads only the missing ones.
        """
        if fetch and self.down_stride != self.stride:
            raise ValueError("compact down blocks do not support prefetch")
        if tail is not None:
            outs = tail.allocate(self.place, self.h_t, tile_rows(x))
        else:
            outs = [
                ttnn.allocate_tensor_on_device(
                    x.shape,
                    ttnn.bfloat16,
                    x.layout,
                    self.place.mesh,
                    ttnn.L1_MEMORY_CONFIG,
                )
            ]
        if ahead:
            assert router is not None
            router.tell = [
                [core for _, _, core in workers[: self.down_workers]]
                for workers, _ in self.place.chips
            ]
        io = [x, gate_up, down] + (tail.io() if tail else [])
        io += router.io() + [router.out] if router else []
        io += [fetch[0].ring] if fetch else []
        io += [ahead.down, ahead.blocks] if ahead else []
        io += [early.blocks] if early else []
        io += [guess.held] if guess else []
        io += outs
        if self.routed:
            assert routing is not None
            io.insert(1, routing)
        else:
            routing = x
        self.place.run(
            io,
            lambda chip, workers, hub: self._program(
                x,
                routing,
                gate_up,
                down,
                tail,
                router,
                fetch,
                claim,
                ahead,
                early,
                guess,
                outs,
                chip,
                workers,
                hub,
            ),
        )
        return outs if tail else outs[0]

    def _read_defines(
        self, ahead: Early | None, early: Early | None, guess: ExpertGuess | None
    ) -> list[tuple[str, str]]:
        """Kernel defines for what the workers read of the experts' weights, and when."""
        defines: list[tuple[str, str]] = []
        if self.listed is not None:
            defines.append(("ROUTE_LIST", str(self.listed)))
        if early:
            defines.append(("READ_EARLY", str(EARLY_BLOCKS)))
        if guess:
            defines += [("HELD", "1"), *guess.defines()]
        if ahead:
            assert ahead.experts.down_stride == self.stride
            defines += ahead.defines()
        return defines

    def _program(
        self,
        x: ttnn.Tensor,
        route: ttnn.Tensor,
        gate_up: ttnn.Tensor,
        down: ttnn.Tensor,
        tail: Tail | None,
        router: DecodeRouter | None,
        fetch: tuple[Prefetcher, Item, Item] | None,
        claim: Prefetcher | None,
        ahead: Early | None,
        early: Early | None,
        guess: ExpertGuess | None,
        outs: list[ttnn.Tensor],
        chip: int,
        workers: Workers,
        hub_core: ttnn.CoreCoord,
    ):
        out = outs[0]
        height = tile_rows(x)  # tokens in the one tile row of x
        place = self.place
        # Every buffer exists on every core at the same address, so multicasts may cover the grid.
        everywhere = place.everywhere
        cores = [c for _, _, c in workers]
        work_set, hub_set = core_set(cores), core_set([hub_core])
        hub = place.noc(hub_core)
        bf16 = ttnn.bfloat16
        batch = self._batch(height)
        k_max = batch * self.i_t
        depth = 2 if height < 16 else 1  # units of gate/up weights, as L1 permits
        small = (
            8 if guess else 4
        )  # tiles of routing weights, and of what the reader tells the math
        cbs = [
            cb(self.CB_X, self.h_t, bf16, everywhere, rows=height),
            fetch[0].buffer(self.CB_GU)
            if fetch
            else ttnn.cb_descriptor_from_sharded_tensor(self.CB_GU, guess.held)
            if guess
            else cb(self.CB_GU, depth * self.gu_tiles, self.dtype, everywhere),
            cb(self.CB_RW, small, bf16, everywhere, rows=height),
            cb(self.CB_CTL, small, ttnn.uint32, everywhere, 32),
            cb(self.CB_H, 4, bf16, everywhere, rows=height),
            cb(self.CB_HM, k_max, bf16, everywhere, rows=height),
            fetch[0].buffer(self.CB_D)
            if fetch
            else ttnn.cb_descriptor_from_sharded_tensor(self.CB_D, early.blocks)
            if early
            else cb(self.CB_D, batch * self.d_tiles, self.dtype, everywhere),
            cb(self.CB_ACC, DOWN_COLS, ttnn.float32, everywhere, rows=height),
            cb(
                self.CB_ROUTE,
                height,
                bf16,
                everywhere,
                2 * max(16, ahead.experts.experts if ahead else self.experts),
            ),
            cb(self.CB_LIST, 1, ttnn.uint32, everywhere, self._list_bytes()),
            cb(self.CB_OUT, 4 * DOWN_COLS, bf16, everywhere, rows=height),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, everywhere, 0)
            for i in range(4)
        ]
        ex = Exchange(place, self.down_workers, DOWN_COLS, height)
        cbs += ex.buffers()
        sems += ex.semaphores()
        defines = (
            ex.defines()
            + [
                ("MM_FIDELITY", f"MathFidelity::{self.fidelity.name}"),
                ("TILE_H", str(height)),
            ]
            + on_hub(x)
        )
        defines += [
            (name, "1")
            for enabled, name in (
                (self.silu, "USE_SILU"),
                (self.down_stride != self.stride, "COMPACT_DOWN"),
                (self.tilt, "TILT_UNITS"),
                (fetch is not None, "PREFETCHED"),
                (claim is not None, "CLAIM_DRAM"),
            )
            if enabled
        ]
        if guess:
            assert claim is not None
        defines += self._read_defines(ahead, early, guess)
        tail_ct: list[int] = []
        tail_rt: list[int] = []
        if tail is not None:
            cbs = tail.buffers(place, self.down_workers, DOWN_COLS, height) + cbs
            sems += tail.semaphores(place)
            defines += tail.defines()
            tail_ct, tail_rt = tail.accessors(out), tail.writer_args(outs)
        if router is not None:
            cbs += router.buffers(place, chip)
            sems += router.semaphores(place)
        program = ttnn.ProgramDescriptor(kernels=[], semaphores=sems, cbs=cbs)
        common = [
            self.h_t,
            self.i_t,
            self.experts,
            batch,
            self.stride,
            self.down_workers,
            DOWN_COLS,
            place.banks,
            place.per_bank,
            TILE_BYTES[self.dtype],
            int(self.routed),
            hub.x,
            hub.y,
            *ex.gateway_args(chip),
        ]
        reader_ct = common + accessor_args(route)
        if ahead:
            assert router is not None
            reader_ct += accessor_args(router.out)
        writer_ct = common + accessor_args(out) + tail_ct
        hub_ct = common + place.mcast_args() + accessor_args(x, route)
        reader_rt: dict[ttnn.CoreCoord, list[int]] = {}
        writer_rt: dict[ttnn.CoreCoord, list[int]] = {}
        compute_rt: dict[ttnn.CoreCoord, list[int]] = {}
        for q, (bank, w, core) in enumerate(workers):
            reader_rt[core] = [
                route.buffer_address(),
                gate_up.buffer_address(),
                down.buffer_address(),
                bank,
                w,
                q,
            ]
            writer_rt[core] = [out.buffer_address(), bank, w, q] + tail_rt
            compute_rt[core] = [
                int(q < self.down_workers),
                f32_bits(tail.scalar if tail else 1.0),
            ]
            if claim:
                reader_rt[core] += claim.bank_args(chip, q)
            if guess:
                reader_rt[core] += guess.held_args()
            if fetch:
                prefetcher, gu, d = fetch
                reader_rt[core] += [gu.slots[q], d.slots[q]]
                reader_rt[core] += prefetcher.reader_args(gu, chip, q)
                compute_rt[core] += [
                    item.first[q] % prefetcher.slots * SLOT for item in (gu, d)
                ]
            if ahead:
                assert router is not None
                assert fetch is not None
                reader_rt[core] += fetch[0].bank_args(chip, q) + [
                    router.out.buffer_address(),
                    ahead.down.buffer_address(),
                    ahead.blocks.buffer_address(),
                    len(router.cores(place, chip)[1]),
                ]
        hub_rt = {hub_core: [x.buffer_address(), route.buffer_address()]}
        kernels = place.stream_kernels(
            workers,
            "ff_reader.cpp",
            "ff_writer.cpp",
            reader_ct,
            writer_ct,
            reader_rt,
            writer_rt,
            defines,
        ) + [
            kernel(
                "ff_compute.cpp",
                work_set,
                compute_config(
                    ttnn.MathFidelity.HiFi3,
                    full_sync=True,
                    fp32_cbs=[self.CB_ACC, 11],
                ),
                common,
                compute_rt,
                defines,
            ),
            kernel(
                "ff_hub.cpp",
                hub_set,
                ttnn.WriterConfigDescriptor(),
                hub_ct,
                hub_rt,
                defines,
            ),
        ]
        if tail is not None:
            kernels.append(
                tail.hub_kernel(hub_core, self.down_workers, self.h_t * TILE, height)
            )
        if router is not None:
            kernels += router.kernels(place, chip)
        kernels += ex.kernels(program, chip)
        program.kernels = kernels
        return program

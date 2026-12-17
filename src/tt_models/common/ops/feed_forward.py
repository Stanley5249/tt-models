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
    from tt_models.common.ops.placement import Placement, Workers
    from tt_models.common.ops.prefetch import Item, Prefetcher
    from tt_models.common.ops.router import DecodeRouter
    from tt_models.common.ops.tail import Tail


TILE = 32
DOWN_COLS = 4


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


def down_blocks(
    down: torch.Tensor, tp: int, stride: int, shift: int = 0
) -> torch.Tensor:
    """[tp, 1, (shift + E * stride) * 32, I_T * 4 * 32] from [E, H, I]; block slots beyond H/128 and the
    first `shift` blocks stay zero."""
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
        t = torch.cat([t.new_zeros(shift, *t.shape[1:]), t])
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
        gate_cap: float | None = None,
        apart: bool = False,
    ):
        """listed: column of the routing rows from which a token's row lists its selected experts:
        their number, then their ids (see `DecodeRouter`). tilt: in a bank where only one worker
        reads down blocks, the other reads two gate/up units of three (see ff_common.hpp).
        gate_cap: use the softcapped activation of kernels/softcap.hpp.
        apart: cores of their own read the down blocks, in `compact_down` layout. Unpacking a weight tile takes
        64 cycles, so with many live rows per step 24 workers cannot keep up with the DRAM."""
        self.place = place
        self.listed = listed
        self.tilt = tilt
        self.h_t = hidden // TILE
        self.i_t = inter_local // TILE
        self.experts = experts
        self.batch = batch
        self.routed = routed
        self.silu = silu
        self.gate_cap = gate_cap
        self.fidelity = fidelity
        self.dtype = weight_dtype
        self.stride = place.stride
        self.down_workers = self.h_t // DOWN_COLS
        self.down_stride = self.down_workers if compact_down else self.stride
        self.apart = apart
        # An expert has more gate/up units in some banks. It gets its down blocks from the others first.
        self.down_shift = self.i_t % place.banks if apart else 0
        assert not apart or (compact_down and routed and not tilt)
        assert self.h_t % DOWN_COLS == 0
        assert self.down_workers <= self.stride
        self.gu_tiles = 2 * self.h_t
        self.d_tiles = self.i_t * DOWN_COLS

    def activation(self) -> list[tuple[str, str]]:
        """The defines that select the activation in the compute kernels."""
        if self.gate_cap is not None:
            return [("GATE_CAP", hex(f32_bits(self.gate_cap)))]
        return [("USE_SILU", "1")] if self.silu else []

    def _streams(self) -> list[list[tuple[int, float]]]:
        """With `apart`, the banks that every worker reads and how many tiles of an expert from each."""
        banks = self.place.banks
        units = [
            [(q % banks, self.i_t / self.stride * self.gu_tiles)]
            for q in range(self.stride)
        ]
        # The first bank of an expert's blocks changes with the expert.
        starts = [
            (self.down_shift + e * self.down_workers) % banks for e in range(banks)
        ]
        firsts = sorted(set(starts))
        return units + [
            [((s + q) % banks, self.d_tiles / len(firsts)) for s in firsts]
            for q in range(self.down_workers)
        ]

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
    ):
        """x: one `row_tiles` tile row of tokens. routing [1, 1, >= T, E] bf16 ROW_MAJOR (zeros
        where not selected) or None.

        Returns the sum of both chips' outputs, a `row_tiles` tensor like x, or with a tail the list
        of the tail's outputs. A `DecodeRouter` runs next to the program, on idle cores. fetch:
        (prefetcher, item of gate_up, item of down). claim: the `Prefetcher` that must not read
        while the workers do.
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
        io = [x, gate_up, down] + (tail.io() if tail else [])
        io += router.io() + [router.out] if router else []
        io += [fetch[0].ring] if fetch else []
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
                outs,
                chip,
                workers,
                hub,
            ),
        )
        return outs if tail else outs[0]

    def _apart_workers(
        self, chip: int
    ) -> tuple[Workers, list[int], list[list[ttnn.CoreCoord]], list[int]]:
        """The workers when the down projections have cores of their own, their numbers as down workers,
        the down cores of every chip, and the NoC that each worker of this chip reads over."""
        place = self.place
        chosen = [place.spread(c, self._streams()) for c in range(len(place.chips))]
        downs = [[core for core, _ in c[self.stride :]] for c in chosen]
        workers = [
            (i % place.banks, min(i // place.banks, place.per_bank), core)
            for i, (core, _) in enumerate(chosen[chip][: self.stride])
        ] + [(0, place.per_bank, core) for core in downs[chip]]
        # Numbers of down workers start at 0, and the others get one that is none.
        numbers = [self.stride] * self.stride + list(range(self.down_workers))
        return workers, numbers, downs, [noc for _, noc in chosen[chip]]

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
        downs = nocs = None
        q_of = list(range(len(workers)))
        if self.apart:
            workers, q_of, downs, nocs = self._apart_workers(chip)
        cores = [c for _, _, c in workers]
        work_set, hub_set = core_set(cores), core_set([hub_core])
        hub = place.noc(hub_core)
        bf16 = ttnn.bfloat16
        # Experts per pass; full tiles of rows take half, which leaves L1 to the prefetcher's rings.
        batch = self.batch if height < 32 or not self.routed else self.batch // 2
        slots = 1
        gu_cores = d_cores = everywhere
        depth = 2 if height < 16 else 1  # units of gate/up weights, as L1 permits
        deep = batch  # experts of down blocks
        if downs is not None:
            batch, slots = batch // 2, 4
            # They come last, so the other buffers have one address on all cores.
            gu_cores, d_cores = core_set(cores[: self.stride]), core_set(downs[chip])
            # The down projections run late. Reading them far ahead would take DRAM time from the gate/up units,
            # which everything waits for.
            depth, deep = 8 if height < 16 else 6, 4
        k_max = batch * self.i_t
        cbs = [
            cb(self.CB_X, self.h_t, bf16, everywhere, rows=height),
            cb(self.CB_RW, 4, bf16, everywhere, rows=height),
            cb(self.CB_CTL, 4, ttnn.uint32, everywhere, 32),
            cb(self.CB_H, 4, bf16, everywhere, rows=height),
            cb(self.CB_HM, slots * k_max, bf16, everywhere, rows=height),
            cb(self.CB_ACC, DOWN_COLS, ttnn.float32, everywhere, rows=height),
            cb(self.CB_ROUTE, height, bf16, everywhere, 2 * max(16, self.experts)),
            cb(self.CB_LIST, 1, ttnn.uint32, everywhere, self._list_bytes()),
            cb(self.CB_OUT, 4 * DOWN_COLS, bf16, everywhere, rows=height),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, everywhere, 0)
            for i in [*range(4), *range(8, 7 + slots)]
        ]
        ex = Exchange(place, self.down_workers, DOWN_COLS, height, downs)
        cbs += ex.buffers()
        if fetch:
            cbs += [fetch[0].buffer(i) for i in (self.CB_GU, self.CB_D)]
        else:
            cbs += [
                cb(self.CB_GU, depth * self.gu_tiles, self.dtype, gu_cores),
                cb(self.CB_D, deep * self.d_tiles, self.dtype, d_cores),
            ]
        sems += ex.semaphores()
        defines = (
            ex.defines()
            + [
                ("MM_FIDELITY", f"MathFidelity::{self.fidelity.name}"),
                ("TILE_H", str(height)),
                ("SLOTS", str(slots)),
                ("UNIT_DEPTH", "3"),
                # Reads of the down projections compete with the gate/up units for the same DRAM banks.
                ("DOWN_DEPTH", "2" if self.apart else "1"),
            ]
            + on_hub(x)
        )
        options: list[tuple[object, str, object]] = [
            (self.tilt, "TILT_UNITS", 1),
            (self.down_stride != self.stride, "COMPACT_DOWN", self.down_shift),
            (self.listed is not None, "ROUTE_LIST", self.listed),
            (fetch, "PREFETCHED", 1),
            (claim, "CLAIM_DRAM", 1),
        ]
        defines += [(name, str(value)) for enabled, name, value in options if enabled]
        defines += self.activation()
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
            len(workers),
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
        writer_ct = common + accessor_args(out) + tail_ct
        hub_ct = common + place.mcast_args() + accessor_args(x, route)
        reader_rt: dict[ttnn.CoreCoord, list[int]] = {}
        writer_rt: dict[ttnn.CoreCoord, list[int]] = {}
        compute_rt: dict[ttnn.CoreCoord, list[int]] = {}
        for i, (bank, w, core) in enumerate(workers):
            q = q_of[i]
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
            if fetch:
                prefetcher, gu, d = fetch
                reader_rt[core] += [gu.slots[q], d.slots[q]]
                reader_rt[core] += prefetcher.reader_args(gu, chip, q)
                compute_rt[core] += [
                    item.first[q] % prefetcher.slots * SLOT for item in (gu, d)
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
            nocs,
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

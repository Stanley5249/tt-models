"""Gated Residual ("hyper-connection") mix of Qwen4 as one program per chip (see kernels/hyper.hpp).

Both chips run the same program on replicated weights, so the residual streams stay replicated and
no chip exchange is needed. Worker q owns column tiles q * NCOL .. q * NCOL + NCOL - 1 of every
stream and streams its own block of the down and up projections from DRAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch
import ttnn

from tt_models.common.device import HIFI3
from tt_models.common.ops.norm import f32_bits
from tt_models.common.ops.prefetch import SLOT, Fetch, Item, Prefetcher
from tt_models.common.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    compute_config,
    core_set,
    row_tiles,
    writer_config,
)
from tt_models.common.ops.router import CB_X as ROUTER_X
from tt_models.common.ops.router import SEM_X, DecodeRouter
from tt_models.models.qwen4.ops import kernel
from tt_models.models.qwen4.ops.mix_prefill import mix_gate, mix_norm, selector
from tt_models.models.qwen4.ops.pages import PageGather

if TYPE_CHECKING:
    from collections.abc import Callable

    from tt_models.common.ops.placement import Placement, Workers


TILE = 32
WORKERS = 32
ROW = 8  # tiles of a weight row: the low-rank tiles, or a worker's x tiles
SLOT_ROWS = SLOT // ROW
RING_CB = 24  # CB_RING of kernels/hyper.hpp
# The most rows of a mix that runs a router as well (`route`): above them, the reducer's input
# buffers, which lie on every core, leave the router's buffers too little L1.
ROUTE_ROWS = 8


@dataclass
class HyperWeights:
    """Device weights of one Gated Residual."""

    blocks: ttnn.Tensor  # DRAM, one shard per worker: Wd block then Wu block
    # one row per worker in its bank, which its reader repeats over the rows
    gamma: ttnn.Tensor
    combine: bool
    norm: ttnn.Tensor  # gamma / S as row-major [1, S, 1, H], for prefill


def pack_hyper(
    norm: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    inject: torch.Tensor | None,
    streams: int,
    workers: int = WORKERS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host layouts from the checkpoint tensors.

    norm [S*H] (stored as w, applied as 1 + w), down [L, S*H], up [S*H, L], inject [S, S*H] or None.
    Returns the weight blocks [1, 1, W * 32, B * 32] and gamma / S per worker [W, K_T * 32]. A
    block is `block_slots` slots of SLOT tiles, laid out as kernels/hyper.hpp describes.
    """
    width = norm.shape[0]
    hidden = width // streams
    h_t = hidden // TILE
    ncol = h_t // workers
    assert ncol * workers == h_t
    low = down.shape[0]
    low_t = low // TILE
    gamma = 1.0 + norm.float()
    wd = down.float().T  # [S*H, L]; the inputs carry gamma / S
    if inject is not None:
        wi = inject.float().T  # [S*H, S]
        wd = torch.cat([wd, torch.nn.functional.pad(wi, (0, TILE - streams))], dim=1)
    wu = up.float().T  # [L, S*H]

    def tiles(m: torch.Tensor) -> torch.Tensor:
        """[R*32, C*32] -> [R, C, 32, 32]"""
        r, c = m.shape[0] // TILE, m.shape[1] // TILE
        return m.reshape(r, TILE, c, TILE).permute(0, 2, 1, 3)

    wd_t, wu_t = tiles(wd), tiles(wu)
    blocks: list[torch.Tensor] = []
    gammas: list[torch.Tensor] = []
    g_t = (gamma / streams).reshape(-1, TILE)  # [S*H_T, 32]
    k_t = streams * ncol
    assert low_t == ROW
    assert k_t == ROW
    wd_slots, wu_slots = -(-k_t // SLOT_ROWS), -(-low_t // SLOT_ROWS)
    inject_at = (k_t - (wd_slots - 1) * SLOT_ROWS) * low_t
    for q in range(workers):
        cols = [s * h_t + q * ncol + j for s in range(streams) for j in range(ncol)]
        d = wd_t[cols]  # [K_T, wd_cols, 32, 32]
        u = wu_t[:, cols]  # [low_t, K_T, 32, 32]
        block = torch.zeros((wd_slots + wu_slots) * SLOT, TILE, TILE)
        for k in range(k_t):
            at = k // SLOT_ROWS * SLOT + k % SLOT_ROWS * ROW
            block[at : at + low_t] = d[k, :low_t]
        if inject is not None:
            at = (wd_slots - 1) * SLOT + inject_at
            block[at : at + k_t] = d[:, low_t]
        for low in range(low_t):
            at = (wd_slots + low // SLOT_ROWS) * SLOT + low % SLOT_ROWS * ROW
            block[at : at + k_t] = u[low]
        blocks.append(block)
        gammas.append(g_t[cols].reshape(-1))
    block = torch.stack(blocks)  # [W, B, 32, 32]
    block = block.permute(0, 2, 1, 3).reshape(1, 1, workers * TILE, -1)
    return block.to(torch.bfloat16), torch.stack(gammas)


def hyper_pages(
    streams: int, h_t: int, low_t: int, combine: bool, workers: int = WORKERS
) -> tuple[torch.Tensor, torch.Tensor]:
    """The tiles of the plain prefill weights in the blocks of `pack_hyper`, as pages of the blocks
    tensor: Wd (with the injection column tile) as [S * H, L (+ 32)] and Wu as [L, S * H]."""
    ncol = h_t // workers
    k_t = streams * ncol
    wd_slots = -(-k_t // SLOT_ROWS)
    block = (wd_slots + -(-low_t // SLOT_ROWS)) * SLOT
    inject_at = (k_t - (wd_slots - 1) * SLOT_ROWS) * low_t

    def owner(s: int, h: int) -> tuple[int, int]:
        """The worker of column tile h of stream s, and the tile's index among its K_T tiles."""
        q, j = divmod(h, ncol)
        return q * block, s * ncol + j

    down: list[int] = []
    up: list[int] = []
    for s in range(streams):
        for h in range(h_t):
            base, k = owner(s, h)
            at = base + k // SLOT_ROWS * SLOT + k % SLOT_ROWS * ROW
            down += range(at, at + low_t)
            if combine:
                down.append(base + (wd_slots - 1) * SLOT + inject_at + k)
    for low in range(low_t):
        for s in range(streams):
            for h in range(h_t):
                base, k = owner(s, h)
                up.append(
                    base
                    + (wd_slots + low // SLOT_ROWS) * SLOT
                    + low % SLOT_ROWS * ROW
                    + k
                )
    return torch.tensor(down), torch.tensor(up)


def gamma_pages(gamma: torch.Tensor, rows: int) -> torch.Tensor:
    """gamma / S per worker [W, K_T * 32] -> row q holds worker q's K_T tiles of `rows` equal rows."""
    pages = [to_row_tiles(g.reshape(1, -1).expand(rows, -1)).reshape(-1) for g in gamma]
    return torch.stack(pages).reshape(1, 1, len(pages), -1)


class HyperMix:
    """The program; one instance serves every Gated Residual of the model."""

    CB: ClassVar[dict[str, int]] = {
        name: i
        for i, name in enumerate(
            [
                "X",
                "Y",
                "WI",
                "W",
                "G",
                "XN",
                "SQ",
                "SEL",
                "SUM",
                "INV",
                "XS",
                "U",
                "LOW",
                "MIX",
                "RIN",
                "RSEL",
                "CONST",
                "RTOT",
                "RINV",
                "RLOW",
                "RW",
                "RU",
            ]
        )
    }

    def __init__(
        self,
        place: Placement,
        hidden: int,
        streams: int,
        low: int,
        eps: float,
        dtype: ttnn.DataType = ttnn.bfloat8_b,
        workers: int = WORKERS,
    ):
        self.place = place
        self.h_t = hidden // TILE
        self.streams = streams
        self.low_t = low // TILE
        self.eps = eps
        self.dtype = dtype
        self.workers = workers
        self.ncol = self.h_t // workers
        self.k_t = streams * self.ncol
        # Workers first next to the banks that hold their blocks, the reducer on a spare core.
        # The cores left over run a router after the mix (see `__call__`).
        self.cores: list[list[ttnn.CoreCoord]] = []
        self._reducer: list[ttnn.CoreCoord] = []
        self.spare: list[list[ttnn.CoreCoord]] = []
        for chip, (bank_workers, _hub) in enumerate(place.chips):
            pool = [c for _, _, c in bank_workers]
            pool += place.idle[chip] + [place.gateways[chip]]
            assert len(pool) > workers
            self.cores.append(pool[:workers])
            self._reducer.append(pool[workers])
            self.spare.append(pool[workers + 1 :])
        # The stream selectors (ones in column s) as one page per worker, read with gamma before the
        # weight streams fill the banks; building them with stores takes a few microseconds.
        sel = torch.zeros(streams, TILE, TILE)
        for i in range(streams):
            sel[i, :, i] = 1.0
        page = to_row_tiles(sel.permute(1, 0, 2).reshape(TILE, -1)).reshape(1, -1)
        self.sel = ttnn.from_torch(
            page.expand(workers, -1).reshape(1, 1, workers, -1).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=place.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(place.mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # Prefill's plain weights, with and without the injection column. Every persistent tensor
        # exists before traces are captured.
        S, H, L = streams, self.h_t * TILE, self.low_t * TILE
        self.gathers: dict[bool, tuple[PageGather, PageGather]] = {}
        for combine in (False, True):
            down, up = hyper_pages(S, self.h_t, self.low_t, combine, workers)
            width = L + (TILE if combine else 0)
            self.gathers[combine] = (
                PageGather(place.mesh, down, shape=[1, 1, S * H, width]),
                PageGather(place.mesh, up, shape=[1, 1, L, S * H]),
            )
        self.row_sum = selector(place.mesh)  # mix_norm's row-sum tile

    def block_tiles(self) -> int:
        slots = -(-self.k_t // SLOT_ROWS) + -(-self.low_t // SLOT_ROWS)
        return slots * SLOT

    def prefetch(self, weights: HyperWeights, prefetcher: Prefetcher) -> Item:
        """Plan the blocks of the workers next to the banks for a prefetched call; the others read
        theirs from the DRAM."""
        return prefetcher.add(weights.blocks, self.block_tiles(), self.place.stride)

    def upload(
        self,
        mesh: ttnn.MeshDevice,
        norm: torch.Tensor,
        down: torch.Tensor,
        up: torch.Tensor,
        inject: torch.Tensor | None,
    ) -> HyperWeights:
        combine = inject is not None
        block, gamma = pack_hyper(norm, down, up, inject, self.streams, self.workers)
        replicate = ttnn.ReplicateTensorToMesh(mesh)
        blocks = ttnn.from_torch(
            block,
            dtype=self.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=replicate,
            memory_config=self.place.shard_memory_config(self.block_tiles()),
        )
        # interleaved row-major pages: worker q's page lands in bank q % banks, next to the worker
        g = ttnn.from_torch(
            gamma_pages(gamma, 1),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=replicate,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        norm = ttnn.from_torch(
            gamma.reshape(self.workers, self.streams, self.ncol * TILE)
            .permute(1, 0, 2)
            .reshape(1, self.streams, 1, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=replicate,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return HyperWeights(blocks, g, combine, norm)

    def __call__(
        self,
        x: ttnn.Tensor,
        weights: HyperWeights,
        y: ttnn.Tensor | None = None,
        w_in: ttnn.Tensor | None = None,
        fetch: Fetch | None = None,
    ):
        """x: residual `row_tiles` [S * H_T]; with y [H_T] and w_in [S] (an earlier mix's injection
        weights) first adds y * w_s to every stream. With `fetch` (see `prefetch`) the workers next
        to the banks take their weights from the prefetcher.

        Returns (mixed [H_T] on the hub, residual after injection or x, injection weights [S] or None).
        """
        out, _ = self._mix(x, weights, y, w_in, fetch, None)
        return out

    def can_route(self, rows: int) -> bool:
        return rows <= ROUTE_ROWS

    def route(
        self,
        router: Callable[..., DecodeRouter],
        x: ttnn.Tensor,
        weights: HyperWeights,
        y: ttnn.Tensor | None = None,
        w_in: ttnn.Tensor | None = None,
        fetch: Fetch | None = None,
    ):
        """`__call__`, and the routing of the mixed rows in the same program: router(mixed, cores=,
        after=) builds a `DecodeRouter` that runs on the cores the mix leaves spare, whose matmul cores
        read their weights during the mix. Returns the outputs of `__call__` and the router."""
        out, r = self._mix(x, weights, y, w_in, fetch, router)
        assert r is not None
        return *out, r

    def _mix(
        self,
        x: ttnn.Tensor,
        weights: HyperWeights,
        y: ttnn.Tensor | None,
        w_in: ttnn.Tensor | None,
        fetch: Fetch | None,
        router: Callable[..., DecodeRouter] | None,
    ):
        mesh = self.place.mesh
        rows = x.shape[3] // TILE
        assert rows < TILE, rows
        inject = y is not None
        x_out = row_tiles(mesh, self.streams * self.h_t, rows) if inject else None
        mixed = self.place.row_tiles(self.h_t, rows)
        w_out = row_tiles(mesh, self.streams, rows) if weights.combine else None
        ins = [x, weights.blocks, weights.gamma, self.sel] + (
            [y, w_in] if inject else []
        )
        outs = [t for t in (x_out, w_out) if t is not None] + [mixed]
        r = None
        if router is not None:
            r = router(mixed, cores=self.spare, after=self.workers, pushed=True)
            ins += r.io()[1:]
            outs.append(r.out)
        if fetch:
            ins.append(fetch[1].ring)
        self.place.run(
            ins + outs,
            lambda chip, _w, _h: self._program(
                chip, rows, x, weights, y, w_in, x_out, mixed, w_out, fetch, r
            ),
        )
        return (mixed, (x if x_out is None else x_out), w_out), r

    def plain(self, weights: HyperWeights) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Plain copies of a mix's blocks for prefill: Wd [1, 1, S * H, L (+ 32)] and
        Wu [1, 1, L, S * H]."""
        down, up = self.gathers[weights.combine]
        return down(weights.blocks), up(weights.blocks)

    def prefill(
        self,
        x: ttnn.Tensor,
        weights: HyperWeights,
        y: ttnn.Tensor | None = None,
        w: ttnn.Tensor | None = None,
    ):
        """The mix of T rows: x [1, S, T, H]; with y [1, 1, T, H] and w [1, S, T, 1] it first adds
        y * w_s to every stream, and frees x.

        Returns (mixed [1, 1, T, H], the residual after injection, injection weights [1, S, T, 1]
        or None).
        """
        S, L = self.streams, self.low_t * TILE
        T = x.shape[2]
        gamma = ttnn.to_layout(weights.norm, ttnn.TILE_LAYOUT)
        injection = () if y is None else (y, w)
        xn, residual = mix_norm(x, gamma, self.row_sum, self.eps, *injection)
        gamma.deallocate(True)
        if y is not None:
            x.deallocate(True)
        down, up = self.plain(weights)
        d = ttnn.matmul(xn, down, compute_kernel_config=HIFI3, dtype=ttnn.float32)
        down.deallocate(True)
        low = ttnn.silu(ttnn.slice(d, [0, 0, 0, 0], [1, 1, T, L]))
        low16 = ttnn.typecast(low, ttnn.bfloat16)
        low.deallocate(True)
        u = ttnn.matmul(low16, up, compute_kernel_config=HIFI3)
        up.deallocate(True)
        low16.deallocate(True)
        mixed = mix_gate(u, xn, S)
        u.deallocate(True)
        xn.deallocate(True)
        w_out = None
        if weights.combine:
            wi = ttnn.slice(d, [0, 0, 0, L], [1, 1, T, L + S])
            wi = ttnn.multiply(ttnn.sigmoid(wi), 2.0)
            w_out = ttnn.typecast(ttnn.permute(wi, [0, 3, 2, 1]), ttnn.bfloat16)
        d.deallocate(True)
        return mixed, residual, w_out

    def _program(
        self,
        chip: int,
        rows: int,
        x: ttnn.Tensor,
        weights: HyperWeights,
        y: ttnn.Tensor | None,
        w_in: ttnn.Tensor | None,
        x_out: ttnn.Tensor | None,
        mixed: ttnn.Tensor,
        w_out: ttnn.Tensor | None,
        fetch: Fetch | None,
        router: DecodeRouter | None,
    ):
        place, cbi = self.place, self.CB
        everywhere = place.everywhere
        workers = self.cores[chip]
        combine = weights.combine
        inject = y is not None
        wd_cols = self.low_t + (1 if combine else 0)
        red = self._reducer[chip]
        gamma = weights.gamma
        S, K_T, NCOL, LOW_T = self.streams, self.k_t, self.ncol, self.low_t
        bf16, f32 = ttnn.bfloat16, ttnn.float32
        block = self.block_tiles()
        # with a prefetcher, the workers next to the banks take their blocks from its ring
        ringed = workers[: self.place.stride] if fetch else []
        direct = workers[len(ringed) :]

        def rt(index: int, pages: int, fmt: ttnn.DataType):
            return cb(index, pages, fmt, everywhere, rows=rows)

        cbs = [
            rt(cbi["X"], K_T, bf16),
            rt(cbi["Y"], NCOL, bf16),
            rt(cbi["WI"], S, bf16),
            cb(cbi["W"], block, self.dtype, core_set(direct) if fetch else everywhere),
            rt(cbi["G"], K_T, bf16),
            rt(cbi["XN"], K_T, bf16),
            rt(cbi["SQ"], S, f32),
            cb(cbi["SEL"], S, bf16, everywhere),
            rt(cbi["SUM"], 1, f32),
            rt(cbi["INV"], S, f32),
            rt(cbi["XS"], K_T, bf16),
            rt(cbi["U"], wd_cols, f32),
            rt(cbi["LOW"], LOW_T, bf16),
            rt(cbi["MIX"], NCOL, bf16),
            # the workers write to the reducer's buffers at their own addresses of them
            cb(cbi["RIN"], rows, f32, everywhere),
            cb(cbi["RU"], wd_cols * rows, f32, everywhere),
            rt(cbi["RSEL"], rows, bf16),
            cb(cbi["CONST"], S, bf16, everywhere),
            rt(cbi["RTOT"], 1, f32),
            rt(cbi["RINV"], S, f32),
            rt(cbi["RLOW"], LOW_T, bf16),
            rt(cbi["RW"], S, bf16),
        ]
        if fetch:
            cbs.append(fetch[1].buffer(RING_CB))
        sems = [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, everywhere, 0)
            for i in range(3)
        ]
        common = [
            self.workers,
            NCOL,
            S,
            LOW_T,
            int(inject),
            int(combine),
            TILE_BYTES[self.dtype],
        ]
        defines = [("TILE_H", str(rows))]
        y_t = y if inject else x
        wi_t = w_in if inject else x
        assert wi_t is not None
        xo_t = x_out if x_out is not None else x
        wo_t = w_out if w_out is not None else x
        reader_ct = common + accessor_args(x, y_t, wi_t, gamma, self.sel) + [self.h_t]
        writer_ct = common + accessor_args(xo_t, mixed) + [self.h_t]
        red_xy = list(_xy(place.noc(red)))
        signal: list[int] = []
        if router is not None:
            targets = router.signal_cores(place, chip)
            signal = [len(targets)] + [v for c in targets for v in _xy(place.noc(c))]
        writer_defines = defines
        if router is not None:
            writer_defines += [("SIGNAL", str(SEM_X)), ("ROUTER_X", str(ROUTER_X))]
        reader_rt: dict[ttnn.CoreCoord, list[int]] = {}
        writer_rt: dict[ttnn.CoreCoord, list[int]] = {}
        ring_rt: dict[ttnn.CoreCoord, list[int]] = {}
        for q, core in enumerate(workers):
            bank = q % place.banks
            offset = (q // place.banks) * block * TILE_BYTES[self.dtype]
            reader_rt[core] = [
                x.buffer_address(),
                y_t.buffer_address(),
                wi_t.buffer_address(),
                gamma.buffer_address(),
                self.sel.buffer_address(),
                weights.blocks.buffer_address(),
                bank,
                offset,
                q,
            ]
            if q < len(ringed):
                assert fetch is not None
                item, prefetcher = fetch
                reader_rt[core] += prefetcher.reader_args(item, chip, q)
                ring_rt[core] = [item.first[q] % prefetcher.slots * SLOT]
            writer_rt[core] = (
                [
                    xo_t.buffer_address(),
                    mixed.buffer_address(),
                    q,
                ]
                + red_xy
                + signal
            )
        red_rt = {red: [wo_t.buffer_address()]}
        red_compute_rt = {red: [f32_bits(self.eps), f32_bits(1.0 / (self.h_t * TILE))]}
        work_set, red_set = core_set(workers), core_set([red])
        compute = compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True)
        ring_defines = defines + [("PREFETCHED", "1"), ("W_CB", str(RING_CB))]
        groups = [(ringed, ring_defines), (direct, defines)]
        kernels = [
            kernel(
                "hyper_writer.cpp",
                work_set,
                ttnn.WriterConfigDescriptor(),
                writer_ct,
                writer_rt,
                writer_defines,
            ),
        ]
        for group, group_defines in groups:
            if not group:
                continue
            kernels += [
                kernel(
                    "hyper_reader.cpp",
                    core_set(group),
                    ttnn.ReaderConfigDescriptor(),
                    reader_ct,
                    {c: reader_rt[c] for c in group},
                    group_defines,
                ),
                kernel(
                    "hyper_compute.cpp",
                    core_set(group),
                    compute,
                    common,
                    {c: ring_rt[c] for c in group if c in ring_rt},
                    group_defines,
                ),
            ]
        kernels += [
            kernel(
                "hyper_reduce.cpp",
                red_set,
                writer_config(1),  # the multicast rectangle is ordered for NoC 1
                common + place.mcast_args() + accessor_args(wo_t),
                red_rt,
                defines,
            ),
            kernel(
                "hyper_reduce_compute.cpp",
                red_set,
                compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
                common,
                red_compute_rt,
                defines,
            ),
        ]
        if router is not None:
            kernels += router.kernels(place, chip)
            sems += router.semaphores(place)
            cbs += router.buffers(place, chip)
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


def _xy(c: ttnn.CoreCoord) -> tuple[int, int]:
    return c.x, c.y


def to_row_tiles(t: torch.Tensor) -> torch.Tensor:
    """[rows, cols * 32] -> the host layout of a `row_tiles` tensor, [1, 1, cols, 32 * rows]."""
    rows, width = t.shape
    cols = width // TILE
    if rows == TILE:
        faces = t.reshape(2, 16, cols, 2, 16).permute(2, 0, 3, 1, 4)
        return faces.reshape(1, 1, cols, TILE * TILE)
    faces = t.reshape(rows, cols, 2, 16).permute(1, 2, 0, 3)
    return faces.reshape(1, 1, cols, TILE * rows)


def from_row_tiles(t: torch.Tensor, rows: int) -> torch.Tensor:
    """Inverse of `to_row_tiles`."""
    cols = t.shape[-2]
    if rows == TILE:
        return t.reshape(cols, 2, 2, 16, 16).permute(1, 3, 0, 2, 4).reshape(rows, -1)
    return t.reshape(cols, 2, rows, 16).permute(2, 0, 1, 3).reshape(rows, -1)


def copy_pages(place: Placement, src: ttnn.Tensor, dst: ttnn.Tensor):
    """Copy the row-major `row_tiles` src to dst of the same shape, in any memory, on the hub of
    each chip (see copy_pages.cpp), so that it runs while the grid is split."""
    pages, page = src.shape[2], src.shape[3] * 2  # bf16 rows
    assert tuple(src.shape) == tuple(dst.shape)
    ct = accessor_args(src, dst)
    stage = min(pages, 8) * page

    def build(_chip: int, _workers: Workers, hub: ttnn.CoreCoord):
        where = core_set([hub])
        rt = {hub: [src.buffer_address(), dst.buffer_address(), pages, page]}
        return ttnn.ProgramDescriptor(
            kernels=[
                kernel(
                    "copy_pages.cpp",
                    where,
                    ttnn.ReaderConfigDescriptor(),
                    ct,
                    rt,
                )
            ],
            semaphores=[],
            cbs=[cb(0, 1, ttnn.uint32, where, page_size=stage)],
        )

    place.run([src, dst], build)


def pick_rows(
    place: Placement, src: ttnn.Tensor, index: ttnn.Tensor, lanes: int
) -> ttnn.Tensor:
    """Row b of a new `row_tiles` tensor of `lanes` rows takes row index[b] of the `row_tiles` src,
    on the hub of each chip (see pick_rows.cpp). index: uint32 [1, 1, 1, 32]. The output lies where
    src does: in the hub's L1 when src is sharded there."""
    pages, rows = src.shape[2], src.shape[3] // TILE
    if src.memory_config().is_sharded():
        dst = place.row_tiles(pages, lanes)
    else:
        dst = row_tiles(place.mesh, pages, lanes)
    ct = [rows, lanes] + accessor_args(src, dst, index)

    def build(_chip: int, _workers: Workers, hub: ttnn.CoreCoord):
        where = core_set([hub])
        rt = {
            hub: [
                src.buffer_address(),
                dst.buffer_address(),
                index.buffer_address(),
                pages,
            ]
        }
        return ttnn.ProgramDescriptor(
            kernels=[
                kernel(
                    "pick_rows.cpp",
                    where,
                    ttnn.ReaderConfigDescriptor(),
                    ct,
                    rt,
                )
            ],
            semaphores=[],
            cbs=[cb(0, 1, ttnn.uint32, where, page_size=128 + 16 * 64 * lanes)],
        )

    place.run([src, index, dst], build)
    return dst

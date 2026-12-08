"""Gated Residual ("hyper-connection") mix of Qwen4 as one program per chip (see kernels/hyper.hpp).

Both chips run the same program on replicated weights, so the residual streams stay replicated and
no chip exchange is needed. Worker q owns column tiles q * NCOL .. q * NCOL + NCOL - 1 of every
stream and streams its own block of the down and up projections from DRAM.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch
import ttnn

from tt_models.models.gemma4.ops.norm import f32_bits
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.gemma4.ops.prefetch import SLOT, Item, Prefetcher
from tt_models.models.gemma4.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    compute_config,
    core_set,
    kernel,
    row_tiles,
    writer_config,
)

KERNELS = Path(__file__).with_name("kernels")
TILE = 32
WORKERS = 32
ROW = 8  # tiles of a weight row: the low-rank tiles, or a worker's x tiles
SLOT_ROWS = SLOT // ROW
RING_CB = 24  # CB_RING of kernels/hyper.hpp
# Token counts with gamma pages on the device; the reducer's input buffers grow with the rows.
GAMMA_ROWS = (1, 2, 4, 8)


@dataclass
class HyperWeights:
    """Device weights of one Gated Residual."""

    blocks: ttnn.Tensor  # DRAM, one shard per worker: Wd block then Wu block
    gamma: dict[int, ttnn.Tensor]  # per token count, one page per worker in its bank
    combine: bool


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
    blocks, gammas = [], []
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
        dtype=ttnn.bfloat8_b,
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
        self.cores, self._reducer = [], []
        for chip, (bank_workers, _hub) in enumerate(place.chips):
            pool = [c for _, _, c in bank_workers]
            pool += place.idle[chip] + [place.gateways[chip]]
            assert len(pool) > workers
            self.cores.append(pool[:workers])
            self._reducer.append(pool[workers])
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

    def block_tiles(self) -> int:
        slots = -(-self.k_t // SLOT_ROWS) + -(-self.low_t // SLOT_ROWS)
        return slots * SLOT

    def prefetch(self, weights: HyperWeights, prefetcher: Prefetcher) -> Item:
        """Plan the blocks of the workers next to the banks for a prefetched call; the others read
        theirs from the DRAM."""
        return prefetcher.add(weights.blocks, self.block_tiles(), self.place.stride)

    def upload(self, mesh, norm, down, up, inject) -> HyperWeights:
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
        g = {
            rows: ttnn.from_torch(
                gamma_pages(gamma, rows),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                mesh_mapper=replicate,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for rows in GAMMA_ROWS
        }
        return HyperWeights(blocks, g, combine)

    def __call__(
        self,
        x,
        weights: HyperWeights,
        y=None,
        w_in=None,
        item: Item | None = None,
        prefetcher: Prefetcher | None = None,
    ):
        """x: residual `row_tiles` [S * H_T]; with y [H_T] and w_in [S] (an earlier mix's injection
        weights) first adds y * w_s to every stream. With an `item` (see `prefetch`) the workers next
        to the banks take their weights from the prefetcher.

        Returns (mixed [H_T] on the hub, residual after injection or x, injection weights [S] or None).
        """
        mesh = self.place.mesh
        rows = x.shape[3] // TILE
        assert rows in weights.gamma, rows
        inject = y is not None
        x_out = row_tiles(mesh, self.streams * self.h_t, rows) if inject else None
        mixed = self.place.row_tiles(self.h_t, rows)
        w_out = row_tiles(mesh, self.streams, rows) if weights.combine else None
        ins = [x, weights.blocks, weights.gamma[rows], self.sel] + (
            [y, w_in] if inject else []
        )
        outs = [t for t in (x_out, w_out) if t is not None] + [mixed]
        if item is not None:
            assert prefetcher is not None
            assert prefetcher.ring is not None
            ins.append(prefetcher.ring)
        fetch = (item, prefetcher) if item is not None else None
        self.place.run(
            ins + outs,
            lambda chip, _w, _h: self._program(
                chip, rows, x, weights, y, w_in, x_out, mixed, w_out, fetch
            ),
        )
        return mixed, (x if x_out is None else x_out), w_out

    def _program(self, chip, rows, x, weights, y, w_in, x_out, mixed, w_out, fetch):
        place, cbi = self.place, self.CB
        everywhere = place.everywhere
        workers = self.cores[chip]
        combine = weights.combine
        inject = y is not None
        wd_cols = self.low_t + (1 if combine else 0)
        red = self._reducer[chip]
        gamma = weights.gamma[rows]
        S, K_T, NCOL, LOW_T = self.streams, self.k_t, self.ncol, self.low_t
        bf16, f32 = ttnn.bfloat16, ttnn.float32
        block = self.block_tiles()
        # with a prefetcher, the workers next to the banks take their blocks from its ring
        ringed = workers[: self.place.stride] if fetch else []
        direct = workers[len(ringed) :]

        def rt(index, pages, fmt):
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
        xo_t = x_out if inject else x
        wo_t = w_out if combine else x
        reader_ct = common + accessor_args(x, y_t, wi_t, gamma, self.sel) + [self.h_t]
        writer_ct = common + accessor_args(xo_t, mixed) + [self.h_t]
        red_xy = list(_xy(place.noc(red)))
        reader_rt, writer_rt, ring_rt = {}, {}, {}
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
                item, prefetcher = fetch
                reader_rt[core] += prefetcher.reader_args(item, chip, q)
                ring_rt[core] = [item.first[q] % prefetcher.slots * SLOT]
            writer_rt[core] = [
                xo_t.buffer_address(),
                mixed.buffer_address(),
                q,
            ] + red_xy
        red_rt = {red: [wo_t.buffer_address()]}
        red_compute_rt = {red: [f32_bits(self.eps), f32_bits(1.0 / (self.h_t * TILE))]}
        work_set, red_set = core_set(workers), core_set([red])
        compute = compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True)
        ring_defines = defines + [("PREFETCHED", "1"), ("W_CB", str(RING_CB))]
        groups = [(ringed, ring_defines), (direct, defines)]
        kernels = [
            kernel(
                str(KERNELS / "hyper_writer.cpp"),
                work_set,
                ttnn.WriterConfigDescriptor(),
                writer_ct,
                writer_rt,
                defines,
            ),
        ]
        for group, group_defines in groups:
            if not group:
                continue
            kernels += [
                kernel(
                    str(KERNELS / "hyper_reader.cpp"),
                    core_set(group),
                    ttnn.ReaderConfigDescriptor(),
                    reader_ct,
                    {c: reader_rt[c] for c in group},
                    group_defines,
                ),
                kernel(
                    str(KERNELS / "hyper_compute.cpp"),
                    core_set(group),
                    compute,
                    common,
                    {c: ring_rt[c] for c in group if c in ring_rt},
                    group_defines,
                ),
            ]
        kernels += [
            kernel(
                str(KERNELS / "hyper_reduce.cpp"),
                red_set,
                writer_config(1),  # the multicast rectangle is ordered for NoC 1
                common + place.mcast_args() + accessor_args(wo_t),
                red_rt,
                defines,
            ),
            kernel(
                str(KERNELS / "hyper_reduce_compute.cpp"),
                red_set,
                compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
                common,
                red_compute_rt,
                defines,
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


def _xy(c) -> tuple[int, int]:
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

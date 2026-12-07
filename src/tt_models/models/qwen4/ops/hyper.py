"""Gated Residual ("hyper-connection") mix of Qwen4 as one program per chip (see kernels/hyper.hpp).

Both chips run the same program on replicated weights, so the residual streams stay replicated and
no chip exchange is needed. Worker q owns column tiles q * NCOL .. q * NCOL + NCOL - 1 of every
stream and streams its own block of the down and up projections from DRAM.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import ttnn

from tt_models.models.gemma4.ops.norm import f32_bits
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.gemma4.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    compute_config,
    core_set,
    kernel,
    row_tiles,
)

KERNELS = Path(__file__).with_name("kernels")
TILE = 32
WORKERS = 32
MAX_ROWS = 8  # the reducers' input buffers grow with the rows


@dataclass
class HyperWeights:
    """Device weights of one Gated Residual."""

    blocks: ttnn.Tensor  # DRAM, one shard per worker: Wd block then Wu block
    gamma: ttnn.Tensor  # [1, 1, 32, W * K_T * 32] bf16, gamma / S on every row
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
    Returns the weight blocks [1, 1, W * 32, B * 32] and the gamma tiles [1, 1, 32, W * K_T * 32].
    """
    width = norm.shape[0]
    hidden = width // streams
    h_t = hidden // TILE
    ncol = h_t // workers
    assert ncol * workers == h_t
    low = down.shape[0]
    low_t = low // TILE
    gamma = 1.0 + norm.float()
    wd = (down.float() * gamma[None, :]).T / streams  # [S*H, L]
    if inject is not None:
        wi = (inject.float() * gamma[None, :]).T / streams  # [S*H, S]
        wd = torch.cat([wd, torch.nn.functional.pad(wi, (0, TILE - streams))], dim=1)
    wd_cols = wd.shape[1] // TILE
    wu = up.float().T  # [L, S*H]

    def tiles(m: torch.Tensor) -> torch.Tensor:
        """[R*32, C*32] -> [R, C, 32, 32]"""
        r, c = m.shape[0] // TILE, m.shape[1] // TILE
        return m.reshape(r, TILE, c, TILE).permute(0, 2, 1, 3)

    wd_t, wu_t = tiles(wd), tiles(wu)
    blocks, gammas = [], []
    g_t = tiles((gamma / streams).reshape(1, -1).expand(TILE, -1))[0]  # [S*H_T, 32, 32]
    for q in range(workers):
        cols = [s * h_t + q * ncol + j for s in range(streams) for j in range(ncol)]
        d = wd_t[cols].reshape(-1, TILE, TILE)  # (k, c) order
        u = wu_t[:, cols].reshape(-1, TILE, TILE)  # (k, col) order
        assert d.shape[0] == len(cols) * wd_cols and u.shape[0] == low_t * len(cols)
        blocks.append(torch.cat([d, u]))
        gammas.append(g_t[cols])
    block = torch.stack(blocks)  # [W, B, 32, 32]
    block = block.permute(0, 2, 1, 3).reshape(1, 1, workers * TILE, -1)
    g = torch.cat(gammas).permute(1, 0, 2).reshape(1, 1, TILE, -1)
    return block.to(torch.bfloat16), g.to(torch.bfloat16)


class HyperMix:
    """The program; one instance serves every Gated Residual of the model."""

    CB = dict(
        X=0, Y=1, WI=2, W=3, G=4, XN=5, SQ=6, U=7, INV=8, LOW=9, XS=10, MIX=11,
        RIN=12, CONST=13, RSUM=14, RU=15, RINV=16, RTMP=17, ROUT=18,
    )  # fmt: skip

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
        # Workers first next to the banks that hold their blocks, reducers on the remaining cores.
        self.cores, self._reducers = [], []
        for chip, (bank_workers, _hub) in enumerate(place.chips):
            pool = [c for _, _, c in bank_workers]
            pool += place.idle[chip] + [place.gateways[chip]]
            self.cores.append(pool[:workers])
            self._reducers.append(pool[workers:])

    def block_tiles(self, combine: bool) -> int:
        wd_cols = self.low_t + (1 if combine else 0)
        return self.k_t * wd_cols + self.low_t * self.k_t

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
            memory_config=self.place.shard_memory_config(self.block_tiles(combine)),
        )
        g = ttnn.from_torch(
            gamma,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=replicate,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return HyperWeights(blocks, g, combine)

    def __call__(self, x, weights: HyperWeights, y=None, w_in=None):
        """x: residual `row_tiles` [S * H_T]; with y [H_T] and w_in [S] (an earlier mix's injection
        weights) first adds y * w_s to every stream.

        Returns (mixed [H_T] on the hub, residual after injection or x, injection weights [S] or None).
        """
        mesh = self.place.mesh
        rows = x.shape[3] // TILE
        assert rows <= MAX_ROWS
        inject = y is not None
        x_out = row_tiles(mesh, self.streams * self.h_t, rows) if inject else None
        mixed = self.place.row_tiles(self.h_t, rows)
        w_out = row_tiles(mesh, self.streams, rows) if weights.combine else None
        ins = [x, weights.blocks, weights.gamma] + ([y, w_in] if inject else [])
        outs = [t for t in (x_out, w_out) if t is not None] + [mixed]
        self.place.run(
            ins + outs,
            lambda chip, _w, _h: self._program(
                chip, rows, x, weights, y, w_in, x_out, mixed, w_out
            ),
        )
        return mixed, (x_out if inject else x), w_out

    def _program(self, chip, rows, x, weights, y, w_in, x_out, mixed, w_out):
        place, cbi = self.place, self.CB
        everywhere = place.everywhere
        workers = self.cores[chip]
        combine = weights.combine
        inject = y is not None
        wd_cols = self.low_t + (1 if combine else 0)
        reducers = self._reducers[chip][:wd_cols]
        assert len(reducers) == wd_cols
        S, K_T, NCOL, LOW_T = self.streams, self.k_t, self.ncol, self.low_t
        bf16, f32 = ttnn.bfloat16, ttnn.float32
        block = self.block_tiles(combine)

        def rt(index, pages, fmt):
            return cb(index, pages, fmt, everywhere, rows=rows)

        cbs = [
            rt(cbi["X"], K_T, bf16),
            rt(cbi["Y"], NCOL, bf16),
            rt(cbi["WI"], S, bf16),
            cb(cbi["W"], block, self.dtype, everywhere),
            rt(cbi["G"], K_T, bf16),
            rt(cbi["XN"], K_T, bf16),
            rt(cbi["SQ"], S, f32),
            rt(cbi["U"], wd_cols * S, f32),
            rt(cbi["INV"], S, f32),
            rt(cbi["LOW"], LOW_T, bf16),
            rt(cbi["XS"], K_T, f32),
            rt(cbi["MIX"], NCOL, bf16),
            rt(cbi["RIN"], self.workers * 2 * S, f32),
            cb(cbi["CONST"], S + 1, bf16, everywhere),
            rt(cbi["RSUM"], S, f32),
            rt(cbi["RU"], S, f32),
            rt(cbi["RINV"], S, f32),
            rt(cbi["RTMP"], 1, bf16),
            rt(cbi["ROUT"], S, bf16),
        ]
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
        reader_ct = common + accessor_args(x, y_t, wi_t, weights.gamma) + [self.h_t]
        writer_ct = common + accessor_args(xo_t, mixed) + [self.h_t]
        red_coords = [v for c in reducers for v in _xy(place.noc(c))]
        reader_rt, writer_rt, compute_rt = {}, {}, {}
        for q, core in enumerate(workers):
            bank = q % place.banks
            offset = (q // place.banks) * block * TILE_BYTES[self.dtype]
            reader_rt[core] = [
                x.buffer_address(),
                y_t.buffer_address(),
                wi_t.buffer_address(),
                weights.gamma.buffer_address(),
                weights.blocks.buffer_address(),
                bank,
                offset,
                q,
            ]
            writer_rt[core] = [
                xo_t.buffer_address(),
                mixed.buffer_address(),
                q,
            ] + red_coords
        red_rt = {c: [i, wo_t.buffer_address()] for i, c in enumerate(reducers)}
        red_compute_rt = {
            c: [i, f32_bits(self.eps), f32_bits(1.0 / (self.h_t * TILE))]
            for i, c in enumerate(reducers)
        }
        work_set, red_set = core_set(workers), core_set(reducers)
        kernels = [
            kernel(
                str(KERNELS / "hyper_reader.cpp"),
                work_set,
                ttnn.ReaderConfigDescriptor(),
                reader_ct,
                reader_rt,
                defines,
            ),
            kernel(
                str(KERNELS / "hyper_writer.cpp"),
                work_set,
                ttnn.WriterConfigDescriptor(),
                writer_ct,
                writer_rt,
                defines,
            ),
            kernel(
                str(KERNELS / "hyper_compute.cpp"),
                work_set,
                compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
                common,
                None,
                defines,
            ),
            kernel(
                str(KERNELS / "hyper_reduce.cpp"),
                red_set,
                ttnn.WriterConfigDescriptor(),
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

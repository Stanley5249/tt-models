"""Expert routing weights from the router logits.

For every token: softmax over the experts, keep the top k, renormalize them to
sum 1, and scale each by its per-expert scale. The output is dense with zeros
elsewhere: one row-major page of E bf16 values per token.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ttnn

from tt_models.common.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
    kernel,
    tile_rows,
)

if TYPE_CHECKING:
    import torch

    from tt_models.common.ops.placement import Placement


TILE = 32
CB_X, CB_W, CB_LOGIT, CB_LOGITS, CB_SCRATCH, CB_LISTS = 25, 26, 27, 28, 29, 30
SEM_LOGITS = 10
SEM_X = 11  # `DecodeRouter` with `after`: the router input is ready
PARTS = 4  # shards per column of the router weights


def router_shards(weight: torch.Tensor, chips: int):
    """[chips, 1, shards * 32, K / PARTS * 32] from the [K, E] router weights, shards in DRAM by column."""
    k_t, cols = weight.shape[0] // TILE, weight.shape[1] // TILE
    t = weight.reshape(k_t, TILE, cols, TILE).permute(2, 0, 1, 3)  # [col, k, 32, 32]
    t = t.reshape(cols * PARTS, k_t // PARTS, TILE, TILE)
    t = t.permute(0, 2, 1, 3).reshape(1, cols * PARTS * TILE, k_t // PARTS * TILE)
    return t[None].repeat(chips, 1, 1, 1)


def _rank_defines(
    ranked: int | None,
    gate: bool,
    listed: int | None = None,
    values_at: int | None = None,
) -> list[tuple[str, str]]:
    defines = [] if ranked is None else [("RANKED", str(ranked))]
    if values_at is not None:
        defines.append(("VALUES_AT", str(values_at)))
    if gate:
        defines.append(("GATE", "1"))
    if listed is not None:
        defines.append(("LIST_AT", str(listed)))
    return defines


def route(
    logits: ttnn.Tensor,
    scale: ttnn.Tensor,
    top_k: int,
    ranked: int | None = None,
    gate: bool = False,
    values_at: int | None = None,
):
    """logits [1, 1, T, E] fp32 TILE, scale [1, 1, 1, E] bf16 ROW_MAJOR -> the compact routing
    in DRAM: one bf16 ROW_MAJOR page per 32 tokens, holding for every token the k expert ids in
    ascending order (uint16) and their bf16 weights. ranked, gate: see `DecodeRouter`; with
    `gate`, the route lists the shared expert last, so it has k + 1 entries per token. values_at:
    the logits only rank the experts, and the softmax is over the columns from this one on.
    """
    device = logits.device()
    experts, tokens = scale.shape[3], logits.shape[2]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, tokens // TILE, TILE * 2 * (top_k + gate)]),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    all_cores = grid_cores(device)
    # the route is written 8 tokens of a page at a time, so a RISC-V takes whole units of 8;
    # both data-movement RISC-Vs of a core rank tokens, each with buffers of its own
    unit = 8
    units = tokens // unit
    n = min(-(-units // 2), len(all_cores))
    cores = all_cores[:n]
    where = core_set(cores)
    cols = logits.shape[3] // TILE
    out_bytes = TILE * 4 * (top_k + gate)
    cbs: list[ttnn.CBDescriptor] = []
    for i in range(2):
        cbs += [
            cb(2 * i, cols, ttnn.float32, where),
            cb(2 * i + 1, 1, ttnn.bfloat16, where, 4 * experts + out_bytes),
        ]
    per = [
        unit * (units // (2 * n) + (1 if i < units % (2 * n) else 0))
        for i in range(2 * n)
    ]
    defines = _rank_defines(ranked, gate, values_at=values_at)
    kernels = []
    for i, config in enumerate(
        (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
    ):
        ct = [2 * i, 2 * i + 1, cols, experts, top_k]
        ct += accessor_args(logits, scale, out)
        rt = {
            c: [
                logits.buffer_address(),
                scale.buffer_address(),
                out.buffer_address(),
                sum(per[: 2 * j + i]),
                per[2 * j + i],
            ]
            for j, c in enumerate(cores)
        }
        kernels.append(kernel("router_topk.cpp", where, config, ct, rt, defines))
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([logits, scale, out], program)


def route_rows(
    logits: ttnn.Tensor,
    scale: ttnn.Tensor,
    positions: ttnn.Tensor,
    rows: int,
    top_k: int,
    ranked: int | None = None,
    values_at: int | None = None,
) -> ttnn.Tensor:
    """`route` for the first `rows` tokens of one tile row, a data-movement RISC-V per token. Returns the dense
    routing [1, 1, rows, E] in L1. positions: int32 [1, 1, 1, 32]; a token with a negative one routes nowhere."""
    device, experts = logits.device(), scale.shape[3]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, experts]),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        device,
        ttnn.L1_MEMORY_CONFIG,
    )
    cores = grid_cores(device)[: -(-rows // 2)]
    where = core_set(cores)
    cols = logits.shape[3] // TILE
    cbs: list[ttnn.CBDescriptor] = []
    kernels = []
    defines = [*_rank_defines(ranked, gate=False, values_at=values_at)]
    defines.append(("DENSE_ROWS", "1"))
    io = [logits, scale, out, positions]
    addresses = [t.buffer_address() for t in io]
    for i, config in enumerate(
        (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
    ):
        cbs += [
            cb(2 * i, cols, ttnn.float32, where),
            cb(2 * i + 1, 1, ttnn.bfloat16, where, 4 * experts + 4 * TILE),
        ]
        ct = [2 * i, 2 * i + 1, cols, experts, top_k, *accessor_args(*io)]
        rt = {
            c: [*addresses[:3], 2 * j + i, int(2 * j + i < rows), addresses[3]]
            for j, c in enumerate(cores)
        }
        kernels.append(kernel("router_topk.cpp", where, config, ct, rt, defines))
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([logits, scale, positions, out], program)


class DecodeRouter:
    """Routing of a decode step on cores that the program `FeedForwardOp` leaves idle.

    x: the router input as `row_tiles`, weight: `router_shards`, cur_pos: int32 [T]
    positions; rows with a negative one route nowhere. `out` is the dense routing [1, 1, T, E].
    ranked: only the first `ranked` experts compete; with `gate`, column `ranked` of the routing is
    the sigmoid of its logit, the weight of an always-selected shared expert. cores: per chip, the
    cores to run on instead of the idle ones. after: the router runs inside a program whose other
    cores write x and then increment `SEM_X` of each matmul core (`signal_cores`) `after` times; the
    matmul cores read their weights meanwhile. With `pushed` as well, those cores write x into CB_X
    of the matmul cores themselves, which lies at the same address on every core. lists: the matmul
    cores rank the logits of their column tile, and the top-k cores merge those lists instead of
    ranking all experts (kernels/router_rank.hpp). listed: each routing row also holds, from column
    `listed` on, the number of the token's selected experts and their ids, for `FeedForwardOp`.
    """

    def __init__(
        self,
        x: ttnn.Tensor,
        weight: ttnn.Tensor,
        scale: ttnn.Tensor,
        cur_pos: ttnn.Tensor,
        top_k: int,
        ranked: int | None = None,
        gate: bool = False,
        cores: list[list[ttnn.CoreCoord]] | None = None,
        after: int | None = None,
        pushed: bool = False,
        lists: bool = False,
        listed: int | None = None,
    ):
        self.x, self.weight, self.scale, self.cur_pos = x, weight, scale, cur_pos
        self.top_k = top_k
        self.ranked = ranked
        self.gate = gate
        self.chip_cores = cores
        self.after = after
        self.pushed = pushed
        self.lists = lists
        self.listed = listed
        self.tokens = tile_rows(x)
        self.experts = scale.shape[3]
        self.cols = self.experts // TILE
        self.out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.tokens, self.experts]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            x.device(),
            ttnn.L1_MEMORY_CONFIG,
        )

    def io(self) -> list[ttnn.Tensor]:
        return [self.x, self.weight, self.scale, self.cur_pos]

    def cores(
        self, place: Placement, chip: int
    ) -> tuple[list[ttnn.CoreCoord], list[ttnn.CoreCoord]]:
        """The cores of the matmul and those that rank the experts of a token each."""
        idle = place.idle[chip] if self.chip_cores is None else self.chip_cores[chip]
        spare = idle[self.cols :]
        per = -(-self.tokens // len(spare))
        return idle[: self.cols], spare[: -(-self.tokens // per)]

    def share(self, topk: list[ttnn.CoreCoord]) -> list[tuple[int, int]]:
        """(first token, tokens) of every top-k core."""
        per = -(-self.tokens // len(topk))
        return [(i * per, min(per, self.tokens - i * per)) for i in range(len(topk))]

    def buffers(self, place: Placement, chip: int) -> list[ttnn.CBDescriptor]:
        mm, topk = self.cores(place, chip)
        k, rows = self.x.shape[2], self.tokens
        f32 = ttnn.float32
        x_cores = place.everywhere if self.pushed else core_set(mm)
        out = [
            cb(CB_LOGITS, self.cols, f32, core_set(mm + topk), rows=rows),
            cb(CB_X, k, ttnn.bfloat16, x_cores, rows=rows),
            cb(CB_W, k, ttnn.bfloat16, core_set(mm)),
            cb(CB_LOGIT, 1, f32, core_set(mm), rows=rows),
            cb(CB_SCRATCH, 3, ttnn.bfloat16, core_set(topk), 2 * self.experts),
        ]
        if self.lists:
            # [token of a top-k core][column tile][list of 2 k words]; the matmul cores stage theirs
            # by token of the step
            size = self.tokens * self.cols * 8 * self.top_k
            out.append(
                cb(CB_LISTS, 1, ttnn.uint32, core_set(mm + topk), page_size=size)
            )
        return out

    def signal_cores(self, place: Placement, chip: int) -> list[ttnn.CoreCoord]:
        """The cores whose `SEM_X` the writers of x increment."""
        return self.cores(place, chip)[0]

    def semaphores(self, place: Placement) -> list[ttnn.SemaphoreDescriptor]:
        if self.after:
            return place.semaphores(SEM_LOGITS, SEM_X)
        return place.semaphores(SEM_LOGITS)

    def _list_defines(self, topk: list[ttnn.CoreCoord]) -> list[tuple[str, str]]:
        """The defines of the kernels that rank and merge lists, if `lists`."""
        if not self.lists:
            return []
        values = {
            "CANDIDATES": CB_LISTS,
            "TOP_K": self.top_k,
            "TOP_COLS": self.cols,
            "TOP_RANKED": self.experts if self.ranked is None else self.ranked,
            "TOP_PER": self.share(topk)[0][1],
            "TOP_HALF": -(-self.tokens // 2),
            "TOP_SEM": SEM_LOGITS,
            "LOGIT_CB": CB_LOGIT,
        }
        return [(k, str(v)) for k, v in values.items()]

    def program(self, place: Placement, chip: int):
        """The router as a program of its own."""
        return ttnn.ProgramDescriptor(
            kernels=self.kernels(place, chip),
            semaphores=self.semaphores(place),
            cbs=self.buffers(place, chip),
        )

    def kernels(self, place: Placement, chip: int) -> list[ttnn.KernelDescriptor]:
        mm, topk = self.cores(place, chip)
        k = self.x.shape[2]
        tile_h = [("TILE_H", str(self.tokens))]
        ranks = [v for c in map(place.noc, topk) for v in (c.x, c.y)]
        mm_set = core_set(mm)
        address = [t.buffer_address() for t in (self.x, self.weight)]
        lists = self._list_defines(topk)
        # the readers of the matmul cores send lists as well, to the top-k cores
        reader_tail = [len(topk)] + ranks if self.lists else []
        x_defines: list[tuple[str, str]] = []
        if self.after:
            x_defines = [("X_SEM", str(SEM_X)), ("X_COUNT", str(self.after))]
            x_defines += [("X_PUSHED", "1")] if self.pushed else []
        topk_rt = {
            c: [
                self.cur_pos.buffer_address(),
                self.scale.buffer_address(),
                self.out.buffer_address(),
                first,
                count,
            ]
            for (first, count), c in zip(self.share(topk), topk)
        }
        return [
            kernel(
                "router_reader.cpp",
                mm_set,
                ttnn.ReaderConfigDescriptor(),
                [CB_X, CB_W, k, self.cols, PARTS, place.banks] + accessor_args(self.x),
                {c: address + [i] + reader_tail for i, c in enumerate(mm)},
                tile_h + x_defines + lists,
            ),
            kernel(
                "router_compute.cpp",
                mm_set,
                compute_config(ttnn.MathFidelity.HiFi3, full_sync=True),
                [CB_X, CB_W, CB_LOGIT, k],
                None,
                tile_h,
            ),
            kernel(
                "router_writer.cpp",
                mm_set,
                ttnn.WriterConfigDescriptor(),
                [CB_LOGIT, CB_LOGITS, SEM_LOGITS],
                {c: [i, len(topk)] + ranks for i, c in enumerate(mm)},
                tile_h + lists,
            ),
            kernel(
                "router_topk.cpp",
                core_set(topk),
                ttnn.ReaderConfigDescriptor(),
                [CB_LOGITS, CB_SCRATCH, self.cols, self.experts, self.top_k]
                + accessor_args(self.cur_pos, self.scale, self.out),
                topk_rt,
                tile_h
                + [("DECODE_SEM", str(SEM_LOGITS))]
                + _rank_defines(self.ranked, self.gate, self.listed)
                + lists,
            ),
        ]

"""Qwen4 sparse MoE block in decode: 256 routed experts (top-8) and a shared expert.

The shared expert has the shape of a routed expert, so it is expert 256 of the experts program, and
its routing weight is the sigmoid of its gate: one more column of the router matmul. Each chip holds
half of the intermediate columns of every expert (TP=2), and the experts program adds the other
chip's partial output, so the output is the whole block output on both chips.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import ttnn

from tt_models.common.device import HIFI3, TILE, WeightLoader, all_reduce
from tt_models.common.ops.feed_forward import (
    FeedForwardOp,
    down_blocks,
    gate_up_units,
)
from tt_models.common.ops.routed_experts import routed_experts
from tt_models.common.ops.router import PARTS, DecodeRouter, route, router_shards
from tt_models.models.qwen4.ops.pages import PageGather, plain_router

if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from tt_models.common.ops.placement import Placement
    from tt_models.common.ops.prefetch import Prefetcher
    from tt_models.models.qwen4.checkpoint import Weights


ROUTER_COLS = 288  # router columns: the routed experts, the shared gate, zeros
LIST_AT = 272  # the routing rows list the selected experts from this column (see `DecodeRouter`)


PASS_ROWS = 1024  # the longest prefill pass (`model.PREFILL_ROWS`)


class MoeOps:
    """The programs of the block, shared by all layers."""

    def __init__(
        self,
        place: Placement,
        cfg: Qwen4ExpTextConfig,
        dtype: ttnn.DataType = ttnn.bfloat4_b,
        fidelity: ttnn.MathFidelity = ttnn.MathFidelity.LoFi,
    ):
        self.place = place
        self.routed = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self._staging: ttnn.Tensor | None = None
        assert cfg.norm_topk_prob
        assert cfg.shared_expert_intermediate_size == cfg.moe_intermediate_size
        assert self.routed < ROUTER_COLS
        tp = place.mesh.get_num_devices()
        self.experts = FeedForwardOp(
            place,
            cfg.hidden_size,
            cfg.moe_intermediate_size // tp,
            ROUTER_COLS,
            dtype,
            fidelity,
            silu=True,
            compact_down=True,
            listed=LIST_AT,
            tilt=True,
        )
        self.scale = ttnn.from_torch(
            torch.ones(1, 1, 1, ROUTER_COLS),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=place.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(place.mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        H = cfg.hidden_size
        self.plain_router = PageGather(
            place.mesh, plain_router(H, ROUTER_COLS), shape=[1, 1, H, ROUTER_COLS]
        )

    def staging(self, hidden: int, tokens: int):
        """The routed experts' output rows of a prefill pass of up to `PASS_ROWS` tokens, one
        buffer for every pass, allocated by the first: a pass allocated 36 MiB at once, which
        free DRAM split by earlier passes could fail to hold. None for a longer pass."""
        slots = self.top_k + 1
        if tokens > PASS_ROWS:
            return None
        if self._staging is None:
            self._staging = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, slots * PASS_ROWS, hidden]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                self.place.mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
        return self._staging


class Moe:
    def __init__(
        self,
        loader: WeightLoader,
        weights: Weights,
        cfg: Qwen4ExpTextConfig,
        layer: str,
        key: str,
        ops: MoeOps,
    ):
        self.ops = ops
        self.prefetcher: Prefetcher | None = None
        p = layer + "mlp."
        tp = loader.tp
        op = ops.experts
        place = ops.place

        def get(name: str):
            return weights.tensor(p + name)

        def gate_up():
            shared = torch.cat(
                [
                    get("shared_expert.gate_proj.weight"),
                    get("shared_expert.up_proj.weight"),
                ]
            )
            return gate_up_units(
                torch.cat([get("experts.gate_up_proj"), shared[None]]), tp
            )

        def down():
            shared = get("shared_expert.down_proj.weight")[None]
            return down_blocks(
                torch.cat([get("experts.down_proj"), shared]), tp, op.down_stride
            )

        def router():
            w = torch.zeros(cfg.hidden_size, ROUTER_COLS)
            w[:, : ops.routed] = get("gate.weight").float().T
            w[:, ops.routed] = get("shared_expert_gate.weight").float()[0]
            return router_shards(w, tp)

        def put(
            name: str,
            build: Callable[[], torch.Tensor],
            dtype: ttnn.DataType,
            tiles: int,
        ):
            return loader.put(
                f"{key}.{name}",
                build,
                dtype,
                shard_dim=0,
                memory_config=place.shard_memory_config(tiles),
            )

        self.gate_up = put("moe_gu", gate_up, op.dtype, op.gu_tiles)
        self.down = put("moe_dc", down, op.dtype, op.d_tiles)
        self.router_weight = put(
            "moe_router",
            router,
            ttnn.bfloat16,
            cfg.hidden_size // TILE // PARTS,
        )

    def plan(self, prefetcher: Prefetcher):
        """The experts read their weights themselves: a running prefetcher leaves them the banks."""
        self.prefetcher = prefetcher

    def router(
        self,
        x: ttnn.Tensor,
        cur_pos: ttnn.Tensor,
        *,
        cores: list[list[ttnn.CoreCoord]] | None = None,
        after: int | None = None,
        pushed: bool = False,
    ) -> DecodeRouter:
        """The routing of the mixed block input `row_tiles` x."""
        ops = self.ops
        return DecodeRouter(
            x,
            self.router_weight,
            ops.scale,
            cur_pos,
            ops.top_k,
            ranked=ops.routed,
            gate=True,
            lists=True,
            listed=LIST_AT,
            cores=cores,
            after=after,
            pushed=pushed,
        )

    def route(self, x: ttnn.Tensor, cur_pos: ttnn.Tensor) -> DecodeRouter:
        """`router` as a program of its own."""
        router = self.router(x, cur_pos)
        place = self.ops.place
        place.run(
            router.io() + [router.out],
            lambda chip, _w, _h: router.program(place, chip),
        )
        return router

    def decode(self, x: ttnn.Tensor, router: DecodeRouter) -> ttnn.Tensor:
        """x: the mixed block input as `row_tiles`, routed by `router` -> the block output as
        `row_tiles`, on both chips."""
        claim = self.prefetcher
        if claim is not None and claim.ring is None:
            claim = None
        out = self.ops.experts(
            x, router.out, self.gate_up, self.down, claim=claim, exchange=True
        )
        router.out.deallocate(True)
        return out

    def prefill(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """x: the mixed block input [1, 1, T, H] -> the block output, the same on both chips."""
        ops = self.ops
        router = ops.plain_router(self.router_weight)
        logits = ttnn.linear(x, router, compute_kernel_config=HIFI3, dtype=ttnn.float32)
        router.deallocate(True)
        routes = route(
            logits,
            ops.scale,
            ops.top_k,
            compact=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ranked=ops.routed,
            gate=True,
        )
        logits.deallocate(True)
        out = routed_experts(
            ops.experts,
            x,
            routes,
            0,
            self.gate_up,
            self.down,
            ops.top_k + 1,
            ops.staging(x.shape[3], x.shape[2]),
        )
        routes.deallocate(True)
        return all_reduce(ops.place, out)

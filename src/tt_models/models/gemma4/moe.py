"""Gemma 4 feed-forward block: shared dense MLP plus 128 routed experts (top-8).

Both the dense MLP (intermediate 2112) and every expert (intermediate 704)
are split over the intermediate dimension (TP=2), so each chip reads half of
every selected expert and the load is always balanced. Both partial sums are
all-reduced, because each branch has its own post-norm that needs the full sum.
Prefill instead keeps a whole copy of the dense MLP on every chip, so only the
experts need an all-reduce there.

In decode, both branches run as one `FeedForwardOp` program each. The experts program
computes the union of the experts that the tokens selected, and routing weights of zero
cancel the unselected (token, expert) pairs. In prefill, every expert only computes
the tokens that selected it (`routed_experts`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import ttnn

from tt_models.common.device import (
    DRAM,
    HIFI2,
    HIFI3,
    L1,
    TILE,
    WeightLoader,
    matmul_config,
    norm_weight,
)
from tt_models.common.ops.feed_forward import (
    FeedForwardOp,
    down_blocks,
    gate_up_units,
)
from tt_models.common.ops.guess import guess_weight
from tt_models.common.ops.norm import gamma_tile_row
from tt_models.common.ops.pair_reduce import pair_reduce
from tt_models.common.ops.program import tile_rows
from tt_models.common.ops.routed_experts import routed_experts
from tt_models.common.ops.router import PARTS, DecodeRouter, route, router_shards
from tt_models.common.ops.tail import EXPERTS, MLP, Tail

if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    from tt_models.common.ops.guess import ExpertGuess
    from tt_models.common.ops.placement import Placement
    from tt_models.common.ops.prefetch import Prefetcher
    from tt_models.models.gemma4.checkpoint import WeightSource


class FeedForwardOps:
    """The programs of the block, shared by all layers."""

    def __init__(
        self,
        place: Placement,
        cfg: Gemma4TextConfig,
        mlp_dtype: ttnn.DataType = ttnn.bfloat8_b,
        expert_dtype: ttnn.DataType = ttnn.bfloat4_b,
        expert_fidelity: str = "LoFi",
    ):
        self.place = place
        tp = place.mesh.get_num_devices()
        H = cfg.hidden_size
        assert cfg.num_experts is not None
        self.experts = FeedForwardOp(
            place,
            H,
            cfg.moe_intermediate_size // tp,
            cfg.num_experts,
            expert_dtype,
            getattr(ttnn.MathFidelity, expert_fidelity),
        )
        self.mlp = FeedForwardOp(
            place,
            H,
            cfg.intermediate_size // tp,
            1,
            mlp_dtype,
            ttnn.MathFidelity.HiFi2,
            batch=1,
            routed=False,
        )


def router_weight(ckpt: WeightSource, prefix: str) -> torch.Tensor:
    """[H, E] router weights for a normed residual. HF computes
    softmax((rmsnorm(x) * scale * H^-0.5) @ proj.T), so scale and H^-0.5 are folded into proj."""
    w = ckpt.get(prefix + "router.proj.weight").float()  # [E, H]
    scale = ckpt.get(prefix + "router.scale").float() * w.shape[1] ** -0.5
    return (w * scale[None, :]).T.contiguous()


class FeedForward:
    def __init__(
        self,
        loader: WeightLoader,
        ckpt: WeightSource,
        cfg: Gemma4TextConfig,
        layer_idx: int,
        ops: FeedForwardOps,
    ):
        tp = loader.tp
        self.ops = ops
        self.hidden = H = cfg.hidden_size
        assert cfg.num_experts is not None
        assert cfg.top_k_experts is not None
        self.n_experts = E = cfg.num_experts
        self.top_k = cfg.top_k_experts
        self.eps = cfg.rms_norm_eps
        p = f"layers.{layer_idx}."
        put = loader.put
        rm = ttnn.ROW_MAJOR_LAYOUT

        def norm(name: str):
            return put(
                f"L{layer_idx}.{name}",
                lambda: norm_weight(ckpt.get(p + name + ".weight")),
                layout=rm,
            )

        self.pre_ff = norm("pre_feedforward_layernorm")
        self.pre_ff2 = norm("pre_feedforward_layernorm_2")
        self.post_ff1 = norm("post_feedforward_layernorm_1")
        self.post_ff2 = norm("post_feedforward_layernorm_2")
        self.post_ff = norm("post_feedforward_layernorm")

        def mlp(name: str):
            return ckpt.get(p + f"mlp.{name}_proj.weight")[None]

        def units(
            name: str, op: FeedForwardOp, build: Callable[[], torch.Tensor], tiles: int
        ):
            return put(
                f"L{layer_idx}.{name}",
                build,
                op.dtype,
                shard_dim=0,
                memory_config=op.place.shard_memory_config(tiles),
            )

        self.mlp_gu = units(
            "mlp_gu",
            ops.mlp,
            lambda: gate_up_units(torch.cat([mlp("gate"), mlp("up")], 1), tp),
            ops.mlp.gu_tiles,
        )
        self.mlp_d = units(
            "mlp_d",
            ops.mlp,
            lambda: down_blocks(mlp("down"), tp, ops.mlp.stride),
            ops.mlp.d_tiles,
        )

        # Prefill copies of the MLP, for the multicast matmuls that suit many rows.
        # Every chip holds the whole MLP, so prefill skips its all-reduce.
        self.mlp_gate_up = put(
            f"L{layer_idx}.mlp_gate_up_full",
            lambda: torch.cat([mlp("gate")[0].T, mlp("up")[0].T], -1)[None, None],
            ops.mlp.dtype,
        )
        self.mlp_down = put(
            f"L{layer_idx}.mlp_down_full",
            lambda: mlp("down")[0].T.contiguous()[None, None],
            ops.mlp.dtype,
        )
        self.exp_gu = units(
            "exp_gu",
            ops.experts,
            lambda: gate_up_units(ckpt.get(p + "experts.gate_up_proj"), tp),
            ops.experts.gu_tiles,
        )
        self.exp_d = units(
            "exp_d",
            ops.experts,
            lambda: down_blocks(
                ckpt.get(p + "experts.down_proj"), tp, ops.experts.stride
            ),
            ops.experts.d_tiles,
        )

        self.prefix = p

        def router():
            return router_weight(ckpt, p)[None, None]

        self.router = put(f"L{layer_idx}.router", router, ttnn.bfloat16)
        self.router_shards = put(
            f"L{layer_idx}.router_shards",
            lambda: router_shards(router()[0, 0], tp),
            ttnn.bfloat16,
            shard_dim=0,
            memory_config=ops.place.shard_memory_config(H // TILE // PARTS),
        )
        self.per_expert_scale = put(
            f"L{layer_idx}.per_expert_scale_rm",
            lambda: ckpt.get(p + "router.per_expert_scale").float().reshape(1, 1, 1, E),
            layout=rm,
        )

        def gamma(name: str):
            return put(
                f"L{layer_idx}.{name}_tiles",
                lambda: gamma_tile_row(ckpt.get(p + name + ".weight")),
            )

        self.g_pre_ff = gamma("pre_feedforward_layernorm")
        self.g_pre_ff2 = gamma("pre_feedforward_layernorm_2")
        self.g_post_ff1 = gamma("post_feedforward_layernorm_1")
        self.g_post_ff2 = gamma("post_feedforward_layernorm_2")
        self.g_post_ff = gamma("post_feedforward_layernorm")

    def guess_shards(
        self, loader: WeightLoader, ckpt: WeightSource, fit: torch.Tensor
    ) -> ttnn.Tensor:
        """The weights that guess this layer's experts (see ops/guess.py), with the fit [H, E]."""
        gamma = ckpt.get(self.prefix + "input_layernorm.weight").float()
        weight = guess_weight(router_weight(ckpt, self.prefix), gamma, fit.float())
        return loader.put(
            None,
            lambda: router_shards(weight, loader.tp),
            ttnn.bfloat16,
            shard_dim=0,
            memory_config=self.ops.place.shard_memory_config(
                self.hidden // TILE // PARTS
            ),
        )

    def plan(self, prefetcher: Prefetcher):
        """Add the MLP weights of a decode step to the plan."""
        ops = self.ops.mlp
        self.fetch = (
            prefetcher,
            prefetcher.add(self.mlp_gu, ops.gu_tiles, ops.i_t),
            prefetcher.add(self.mlp_d, ops.d_tiles, ops.down_workers),
        )

    def _rms(self, x: ttnn.Tensor, w: ttnn.Tensor):
        return ttnn.rms_norm(
            x,
            weight=w,
            epsilon=self.eps,
            memory_config=DRAM,
            compute_kernel_config=HIFI3,
        )

    def route(self, residual: ttnn.Tensor) -> ttnn.Tensor:
        """Compact routing of the prefill tokens [1, 1, T, H]."""
        normed = ttnn.rms_norm(
            residual, epsilon=self.eps, memory_config=DRAM, compute_kernel_config=HIFI3
        )
        logits = ttnn.linear(
            normed,
            self.router,
            program_config=matmul_config(normed, self.router),
            compute_kernel_config=HIFI3,
            memory_config=L1,
            dtype=ttnn.float32,
        )
        normed.deallocate(True)
        # `routed_experts` needs most of L1
        out = route(logits, self.per_expert_scale, self.top_k)
        logits.deallocate(True)
        return out

    def _mlp(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """MLP output of many rows [1, 1, T, H]."""

        def linear(a: ttnn.Tensor, w: ttnn.Tensor):
            return ttnn.linear(
                a,
                w,
                program_config=matmul_config(a, w),
                compute_kernel_config=HIFI2,
                memory_config=DRAM,
            )

        gu = linear(x, self.mlp_gate_up)
        t, n = gu.shape[2], gu.shape[3] // 2
        gate = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, t, n])
        up = ttnn.slice(gu, [0, 0, 0, n], [1, 1, t, 2 * n])
        gu.deallocate(True)
        act = ttnn.gelu(gate, variant=ttnn.GeluVariant.Tanh)
        h = ttnn.mul(act, up)
        for a in (gate, up, act):
            a.deallocate(True)
        out = linear(h, self.mlp_down)
        h.deallocate(True)
        return out

    def __call__(self, residual: ttnn.Tensor) -> ttnn.Tensor:
        """residual [1, 1, T, H] replicated. Returns the block output to add to the residual."""
        mlp_in = self._rms(residual, self.pre_ff)
        routing = self.route(residual)
        exp_in = self._rms(residual, self.pre_ff2)
        ops = self.ops
        mlp = self._mlp(mlp_in)
        experts = routed_experts(
            ops.experts, exp_in, routing, self.exp_gu, self.exp_d, self.top_k
        )
        for x in (mlp_in, exp_in, routing):
            x.deallocate(True)
        experts = pair_reduce(self.ops.place, experts)
        a = self._rms(mlp, self.post_ff1)
        b = self._rms(experts, self.post_ff2)
        mlp.deallocate(True)
        experts.deallocate(True)
        s = ttnn.add(a, b)
        a.deallocate(True)
        b.deallocate(True)
        out = self._rms(s, self.post_ff)
        s.deallocate(True)
        return out

    def decode(
        self,
        residual: ttnn.Tensor,
        mlp_in: ttnn.Tensor,
        exp_in: ttnn.Tensor,
        router_in: ttnn.Tensor,
        g_next: ttnn.Tensor,
        scalar: float,
        cur_pos: ttnn.Tensor,
        guess: ExpertGuess | None = None,
    ):
        """Decode block; its programs include the exchange between the chips and the norms.

        residual and the three normed inputs: `row_tiles` tensors in L1; the inputs are freed.
        guess: holds units of the experts that it guessed during the attention.
        Returns (the new residual stream, its norm with weight g_next).
        """
        ops = self.ops
        fetch = self.fetch if self.fetch[0].ring is not None else None
        router = DecodeRouter(
            router_in, self.router_shards, self.per_expert_scale, cur_pos, self.top_k
        )
        routing = router.out
        early = ops.experts.early(self.exp_d, tile_rows(exp_in)) if fetch else None
        (mlp,) = ops.mlp(
            mlp_in,
            None,
            self.mlp_gu,
            self.mlp_d,
            tail=Tail(MLP, self.eps, [self.g_post_ff1]),
            router=router,
            fetch=fetch,
            ahead=early,
        )
        mlp_in.deallocate(True)
        router_in.deallocate(True)
        out = ops.experts(
            exp_in,
            routing,
            self.exp_gu,
            self.exp_d,
            tail=Tail(
                EXPERTS,
                self.eps,
                [self.g_post_ff2, self.g_post_ff, g_next],
                [mlp, residual],
                scalar,
            ),
            claim=fetch and fetch[0],
            early=early,
            guess=guess,
        )
        if early:
            early.blocks.deallocate(True)
        for t in (exp_in, routing, mlp):
            t.deallocate(True)
        return out

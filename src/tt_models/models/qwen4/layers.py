"""The Qwen4 decoder layer and the programs its layers share."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import ttnn

from tt_models.common.device import TILE, WeightLoader
from tt_models.common.ops.prefetch import Item, Prefetcher, fetched
from tt_models.common.ops.program import tile_rows
from tt_models.models.qwen4.attention import Attention, AttentionOps, KVCache
from tt_models.models.qwen4.linear_attention import (
    LinearAttention,
    LinearAttentionOps,
)
from tt_models.models.qwen4.moe import Moe, MoeOps
from tt_models.models.qwen4.ops import qsa
from tt_models.models.qwen4.ops.hyper import HyperMix, HyperWeights
from tt_models.models.qwen4.ple_block import PleBlock

if TYPE_CHECKING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from tt_models.common.ops.placement import Placement
    from tt_models.models.qwen4.checkpoint import Weights
    from tt_models.models.qwen4.ops.gdn import GdnCache
    from tt_models.models.qwen4.steps import Prefill, Step


def free(*tensors: ttnn.Tensor | None):
    for t in tensors:
        if t is not None:
            t.deallocate(True)


class Ops:
    """The programs shared by the layers."""

    def __init__(self, place: Placement, cfg: Qwen4ExpTextConfig):
        self.place = place
        self.hyper = HyperMix(
            place, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank, cfg.rms_norm_eps
        )
        self.linear = LinearAttentionOps(place, cfg)
        self.attention = AttentionOps(place, cfg)
        self.moe = MoeOps(place, cfg)

    def upload_hyper(self, weights: Weights, p: str) -> HyperWeights:
        def get(name: str):
            return weights.tensor(p + name).float()

        inject = None
        if p + "block_inject_weight.weight" in weights.weight_map:
            inject = get("block_inject_weight.weight")
        return self.hyper.upload(
            self.place.mesh,
            get("hc_norm.weight"),
            get("input_mix_weight_down.weight"),
            get("input_mix_weight_up.weight"),
            inject,
        )


class DecoderLayer:
    def __init__(
        self,
        loader: WeightLoader,
        weights: Weights,
        cfg: Qwen4ExpTextConfig,
        layer: str,
        key: str,
        linear: bool,
        ple: bool,
        ops: Ops,
    ):
        """layer: the checkpoint prefix of the layer; key: its prefix in the weight cache."""
        self.ops = ops
        self.attn_hyper = ops.upload_hyper(weights, layer + "attn_hyper_connection.")
        self.mlp_hyper = ops.upload_hyper(weights, layer + "mlp_hyper_connection.")
        self.linear_attn = self.self_attn = None
        if linear:
            self.linear_attn = LinearAttention(loader, weights, layer, key, ops.linear)
        else:
            self.self_attn = Attention(loader, weights, cfg, layer, key, ops.attention)
        self.moe = Moe(loader, weights, cfg, layer, key, ops.moe)
        self.ple = PleBlock(loader, weights, cfg, layer, key) if ple else None
        self.prefetcher: Prefetcher | None = None
        self.attn_item: Item | None = None
        self.mlp_item: Item | None = None

    def plan(self, prefetcher: Prefetcher):
        """Add the layer's prefetched weights to the plan, in the order of their use."""
        self.prefetcher = prefetcher
        block = self.linear_attn or self.self_attn
        assert block is not None
        self.attn_item = self.ops.hyper.prefetch(self.attn_hyper, prefetcher)
        block.plan(prefetcher)
        self.mlp_item = self.ops.hyper.prefetch(self.mlp_hyper, prefetcher)
        self.moe.plan(prefetcher)

    def new_state(self) -> list[GdnCache | ttnn.Tensor]:
        """A lane's state of the layer: the GdnCache or the indexer's raw-key ring, then the PLE
        history if any."""
        state = []
        if self.linear_attn is not None:
            state.append(self.linear_attn.cache())
        if self.self_attn is not None:
            state.append(self.self_attn.ring())
        if self.ple is not None:
            state.append(self.ple.history())
        return state

    def new_kv(
        self,
        mesh: ttnn.MeshDevice,
        blocks: int,
        block_size: int,
        kv_dtype: ttnn.DataType | None = None,
    ) -> KVCache | None:
        """The paged (k, v, indexer) caches of an attention layer, or None; K and V in
        `kv_dtype`, the shared `kv_dtypes` by default."""
        if self.self_attn is None:
            return None
        ops = self.ops.attention
        shapes = [(blocks, ops.n_kv, block_size, ops.dim)] * 2
        shapes.append((qsa.cache_blocks(blocks), 1, TILE, ops.idx_dim))
        dtypes = [*((kv_dtype,) * 2 if kv_dtype else ops.kv_dtypes), ops.idx_dtype]
        k, v, indexer = (
            ttnn.zeros(
                shape,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for shape, dtype in zip(shapes, dtypes, strict=True)
        )
        return k, v, indexer

    def decode(
        self,
        x: ttnn.Tensor,
        y: ttnn.Tensor | None,
        w: ttnn.Tensor | None,
        step: Step,
        states: list[list[GdnCache | ttnn.Tensor]],
        kv: KVCache | None,
    ):
        """x: the residual streams, y and w: the last MoE output and its injection weights (or None).
        states: the layer's state of each lane of the step; kv: its paged caches.
        Returns the next (x, y, w); frees the inputs."""
        hyper = self.ops.hyper
        if self.ple is not None:
            if y is not None:  # inject y first: the PLE gates on the whole residual
                mixed, x2, _ = hyper(x, self.attn_hyper, y, w)
                mixed.deallocate(True)
                free(x, y, w)
                x, y, w = x2, None, None
            x2 = self.ple(x, step.ple, [s[-1] for s in states], step.ple_keep)
            x.deallocate(True)
            x = x2
        fetch = fetched(self.prefetcher, self.attn_item)
        mixed, x2, w1 = hyper(x, self.attn_hyper, y, w, fetch=fetch)
        if x2 is not x:
            free(x, y, w)
        if self.linear_attn is not None:
            out = self.linear_attn.decode(mixed, [s[0] for s in states], step.meta)
        else:
            assert self.self_attn is not None
            assert kv is not None
            out = self.self_attn.decode(mixed, step, kv, [s[0] for s in states])
        mixed.deallocate(True)
        fetch = fetched(self.prefetcher, self.mlp_item)
        if hyper.can_route(tile_rows(x2)):
            route = partial(self.moe.router, cur_pos=step.cur_pos)
            mixed, x3, w2, router = hyper.route(
                route, x2, self.mlp_hyper, out, w1, fetch=fetch
            )
        else:
            mixed, x3, w2 = hyper(x2, self.mlp_hyper, out, w1, fetch=fetch)
            router = self.moe.route(mixed, step.cur_pos)
        free(x2, out, w1)
        y = self.moe.decode(mixed, router)
        mixed.deallocate(True)
        return x3, y, w2

    def prefill(
        self,
        x: ttnn.Tensor,
        y: ttnn.Tensor | None,
        w: ttnn.Tensor | None,
        batch: Prefill,
        state: list[GdnCache | ttnn.Tensor],
        kv: KVCache | None,
    ):
        """`decode` of a prefill pass of one lane: x [1, S, T, H], y [1, 1, T, H], w [1, S, T, 1]."""
        hyper = self.ops.hyper
        if self.ple is not None:
            if y is not None:  # inject y first: the PLE gates on the whole residual
                mixed, x, _ = hyper.prefill(x, self.attn_hyper, y, w)
                free(mixed, y, w)
                y = w = None
            x = self.ple.prefill(x, batch.ple, state[-1], batch.active)
        mixed, x2, w1 = hyper.prefill(x, self.attn_hyper, y, w)
        free(y, w)
        if self.linear_attn is not None:
            out = self.linear_attn.prefill(mixed, state[0], batch.mask, batch.tail)
        else:
            assert self.self_attn is not None
            assert kv is not None
            out = self.self_attn.prefill(mixed, kv, batch.rows, state[0])
        mixed.deallocate(True)
        mixed, x3, w2 = hyper.prefill(x2, self.mlp_hyper, out, w1)
        free(out, w1)
        y = self.moe.prefill(mixed)
        mixed.deallocate(True)
        return x3, y, w2

"""Gemma 4 attention with heads split over the two N300 chips (TP=2).

Sliding layers: 16 Q heads, 8 KV heads, head_dim 256, window 1024.
Global layers: 16 Q heads, 2 KV heads, head_dim 512, K reused as V
(attention_k_eq_v), partial ("proportional") RoPE.

Each chip owns 8 Q heads and the KV heads they read, so attention needs no
communication until the output projection, whose partial sums are all-reduced.

vLLM owns the paged K/V of every layer (`kv_cache.py`): each layer reads and writes
the blocks that its KV-cache group's page table names, at absolute positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
from tt_models.common.ops.dram_linear import DramLinear, linear_blocks
from tt_models.common.ops.heads import concat_heads, qkv_heads
from tt_models.common.ops.pair_reduce import pair_reduce
from tt_models.common.ops.prefetch import fetched
from tt_models.common.ops.program import tile_rows
from tt_models.common.ops.rope import apply_rope
from tt_models.models.gemma4.checkpoint import attention_dims

if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    from tt_models.common.ops.placement import Placement
    from tt_models.common.ops.prefetch import Prefetcher
    from tt_models.common.ops.tail import Tail
    from tt_models.models.gemma4.checkpoint import WeightSource
    from tt_models.models.gemma4.kv_cache import LayerKv


@dataclass(frozen=True)
class AttnShape:
    sliding: bool
    head_dim: int
    n_q: int  # per chip
    n_kv: int  # per chip
    window: int | None


def attn_shape(cfg: Gemma4TextConfig, layer_idx: int, tp: int) -> AttnShape:
    assert cfg.layer_types is not None
    kind = cfg.layer_types[layer_idx]
    head_dim, n_kv = attention_dims(cfg)[kind]
    sliding = kind == "sliding_attention"
    return AttnShape(
        sliding,
        head_dim,
        cfg.num_attention_heads // tp,
        n_kv // tp,
        cfg.sliding_window if sliding else None,
    )


@dataclass
class PrefillGroup:
    """Where the pieces of one prefill pass lie in one KV-cache group."""

    # (first row, rows, block ids): the rows whose K and V go to those blocks
    fills: list[tuple[int, int, ttnn.Tensor]] = field(default_factory=list)
    # (first row, rows, page table, chunk start) of every piece
    reads: list[tuple[int, int, ttnn.Tensor, ttnn.Tensor]] = field(default_factory=list)

    def deallocate(self):
        for t in [f[2] for f in self.fills] + [t for r in self.reads for t in r[2:]]:
            t.deallocate(True)


def head_norm(
    x: ttnn.Tensor,
    weight: ttnn.Tensor,
    eps: float,
    memory_config: ttnn.MemoryConfig = DRAM,
) -> ttnn.Tensor:
    """RMSNorm over head_dim of a [1, H, S, D] or [1, B, H, D] tensor."""
    shape = list(x.shape)
    flat = ttnn.reshape(x, (1, 1, shape[0] * shape[1] * shape[2], shape[3]))
    out = ttnn.rms_norm(
        flat,
        weight=weight,
        epsilon=eps,
        memory_config=memory_config,
        compute_kernel_config=HIFI3,
    )
    return ttnn.reshape(out, shape)


class AttentionOps:
    """The decode projections of one layer kind, shared by its layers."""

    def __init__(
        self,
        place: Placement,
        cfg: Gemma4TextConfig,
        layer_idx: int,
        dtype: ttnn.DataType = ttnn.bfloat8_b,
    ):
        self.place = place
        s = attn_shape(cfg, layer_idx, place.mesh.get_num_devices())
        H = cfg.hidden_size
        n_qkv = (s.n_q + 2 * s.n_kv) * s.head_dim
        # Blocks of 6 or 8 columns keep every block on its own worker and fit the prefetch slots.
        cols = next(c for c in (6, 8) if n_qkv // TILE <= c * 23)
        self.qkv = DramLinear(place, H, n_qkv, cols, dtype)
        self.wo = DramLinear(place, s.n_q * s.head_dim, H, 4, dtype, exchange=True)


class Attention:
    def __init__(
        self,
        loader: WeightLoader,
        ckpt: WeightSource,
        cfg: Gemma4TextConfig,
        layer_idx: int,
        ops: AttentionOps,
        dtype: ttnn.DataType = ttnn.bfloat8_b,
    ):
        tp = loader.tp
        self.cfg = cfg
        self.ops = ops
        self.shape = s = attn_shape(cfg, layer_idx, tp)
        self.eps = cfg.rms_norm_eps
        p = f"layers.{layer_idx}.self_attn."

        def qkv_chips():
            """Per chip [H, qd + 2 kd]: its Q heads, then the K and V heads they read."""
            q = ckpt.get(p + "q_proj.weight")  # [nq*hd, H]
            k = ckpt.get(p + "k_proj.weight")
            v = k if not s.sliding else ckpt.get(p + "v_proj.weight")
            qd, kd = s.n_q * s.head_dim, s.n_kv * s.head_dim
            return [
                torch.cat(
                    [w[c * d : (c + 1) * d] for w, d in ((q, qd), (k, kd), (v, kd))]
                ).T.contiguous()
                for c in range(tp)
            ]

        def wqkv():
            return torch.cat(qkv_chips(), -1)[None, None]  # [1, 1, H, tp*(qd+2kd)]

        def wo():
            return ckpt.get(p + "o_proj.weight").T.contiguous()[
                None, None
            ]  # [1, 1, nq*hd, H]

        self.wqkv = loader.put(f"L{layer_idx}.wqkv", wqkv, dtype, shard_dim=-1)
        self.wo = loader.put(f"L{layer_idx}.wo", wo, dtype, shard_dim=-2)
        rm = ttnn.ROW_MAJOR_LAYOUT
        self.q_norm = loader.put(
            f"L{layer_idx}.q_norm",
            lambda: norm_weight(ckpt.get(p + "q_norm.weight")),
            layout=rm,
        )
        self.k_norm = loader.put(
            f"L{layer_idx}.k_norm",
            lambda: norm_weight(ckpt.get(p + "k_norm.weight")),
            layout=rm,
        )

        # decode copies of the projections, laid out for streaming
        def stream(name: str, op: DramLinear, build: Callable[[], list[torch.Tensor]]):
            return loader.put(
                f"L{layer_idx}.{name}_c{op.cols}",
                lambda: linear_blocks(build(), op.cols),
                dtype,
                shard_dim=0,
                memory_config=op.memory_config(),
            )

        self.qkv_stream = stream("qkv_stream", ops.qkv, qkv_chips)
        self.wo_stream = stream(
            "wo_stream",
            ops.wo,
            lambda: list(ckpt.get(p + "o_proj.weight").T.contiguous().chunk(tp, dim=0)),
        )
        self.gamma_q, self.gamma_k = (
            loader.put(
                f"L{layer_idx}.{name}_tile",
                lambda name=name: (
                    ckpt.get(p + f"{name}.weight").float().reshape(1, 1, 1, -1)
                ),
            )
            for name in ("q_norm", "k_norm")
        )

    def plan(self, prefetcher: Prefetcher):
        """Add the weights of the decode projections to the plan, in the order of their use."""
        self.prefetcher = prefetcher
        self.qkv_item = self.ops.qkv.prefetch(self.qkv_stream, prefetcher)
        self.wo_item = self.ops.wo.prefetch(self.wo_stream, prefetcher)

    # -- prefill -----------------------------------------------------------

    def prefill(
        self,
        h: ttnn.Tensor,
        rope: tuple[ttnn.Tensor, ttnn.Tensor],
        kv: LayerKv,
        group: PrefillGroup,
    ) -> ttnn.Tensor:
        """h: normed rows [1, 1, T, H], replicated. Returns the all-reduced attention output, of the same
        shape. The K and V of the rows go to the cache, and every piece attends to what its page table
        lists up to its own rows, so a token gets the same bits however its prompt is cut into pieces.
        """
        s, rows = self.shape, h.shape[2]
        q, k, v = self._project(h, rope)
        for t, cache in ((k, kv.k), (v, kv.v)):
            packed = ttnn.typecast(t, cache.dtype)
            t.deallocate(True)
            for first, n, blocks in group.fills:
                part = packed
                if n != rows:
                    end = [1, s.n_kv, first + n, s.head_dim]
                    part = ttnn.slice(packed, [0, 0, first, 0], end)
                ttnn.experimental.paged_fill_cache(
                    cache, part, blocks, batch_idx=0, **kv.fill_args()
                )
                if part is not packed:
                    part.deallocate(True)
            packed.deallocate(True)
        outs = []
        for first, n, page_table, start in group.reads:
            part = q
            if n != rows:
                shape = [1, s.n_q, first + n, s.head_dim]
                part = ttnn.slice(q, [0, 0, first, 0], shape)
            outs.append(self._attend(part, kv, page_table, start))
            part.deallocate(True)
        attn = outs[0]
        if len(outs) > 1:
            q.deallocate(True)
            attn = ttnn.concat(outs, dim=2)
            for t in outs:
                t.deallocate(True)
        out = ttnn.experimental.nlp_concat_heads(attn, memory_config=DRAM)
        attn.deallocate(True)
        out2 = ttnn.linear(
            out,
            self.wo,
            program_config=matmul_config(out, self.wo),
            compute_kernel_config=HIFI2,
            memory_config=DRAM,
        )
        out.deallocate(True)
        return pair_reduce(self.ops.place, out2)

    def _attend(
        self, q: ttnn.Tensor, kv: LayerKv, page_table: ttnn.Tensor, start: ttnn.Tensor
    ):
        s = self.shape
        # Chunks of other sizes round differently. Q chunks of one tile row are the only ones that
        # every piece can have, and use the cores best.
        grid = (8, 4) if s.head_dim >= 512 else (8, 8)
        return ttnn.transformer.chunked_scaled_dot_product_attention(
            input_tensor_q=q,
            input_tensor_k=kv.k,
            input_tensor_v=kv.v,
            page_table_tensor=page_table,
            chunk_start_idx_tensor=start,
            scale=1.0,
            sliding_window_size=s.window,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=grid,
                q_chunk_size=TILE,
                k_chunk_size=64,
                exp_approx_mode=False,
            ),
            compute_kernel_config=HIFI3,
            memory_config=DRAM,
            **kv.sdpa_args(),
        )

    def _project(self, h: ttnn.Tensor, rope: tuple[ttnn.Tensor, ttnn.Tensor]):
        """Normalized and rotated Q, K and V heads of the rows h [1, 1, T, H]."""
        s = self.shape
        xqkv = ttnn.linear(
            h,
            self.wqkv,
            program_config=matmul_config(h, self.wqkv),
            compute_kernel_config=HIFI2,
            memory_config=DRAM,
        )
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            xqkv,
            num_heads=s.n_q,
            num_kv_heads=s.n_kv,
            transpose_k_heads=False,
            memory_config=DRAM,
        )
        xqkv.deallocate(True)
        q = self._norm_rope(q, self.q_norm, rope)
        k = self._norm_rope(k, self.k_norm, rope)
        return q, k, head_norm(v, None, self.eps)

    def _norm_rope(
        self, x: ttnn.Tensor, weight: ttnn.Tensor, rope: tuple[ttnn.Tensor, ttnn.Tensor]
    ):
        normed = head_norm(x, weight, self.eps)
        x.deallocate(True)
        out = apply_rope(normed, *rope)
        normed.deallocate(True)
        return out

    # -- decode ------------------------------------------------------------

    def decode(
        self,
        x: ttnn.Tensor,
        rope: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor],
        kv: LayerKv,
        page_table: ttnn.Tensor,
        cur_pos: ttnn.Tensor,
        tail: Tail,
    ) -> list[ttnn.Tensor]:
        """x: normed input as a `row_tiles` tensor of B rows. Returns the outputs of the tail.

        rope: (cos table, sin table, table rows of the users), see `qkv_heads`.
        page_table: int32 [B, width], the rows' page tables in this layer's KV-cache group.
        cur_pos: int32 [B] absolute positions, -1 for inactive rows.
        """
        s = self.shape
        batch = tile_rows(x)
        pre = self.prefetcher
        xqkv = self.ops.qkv(x, self.qkv_stream, fetch=fetched(pre, self.qkv_item))
        q, k, v = qkv_heads(
            self.ops.place,
            xqkv,
            s.n_q,
            s.n_kv,
            s.head_dim,
            self.gamma_q,
            self.gamma_k,
            rope,
            self.eps,
        )
        xqkv.deallocate(True)

        # The fused update has no geometry override for views of another layer's
        # buffer (the global layers'), and needs k and v on cores of their own.
        disjoint = (
            k.memory_config().shard_spec.grid != v.memory_config().shard_spec.grid
        )
        if kv.geometry is None and disjoint:
            ttnn.experimental.paged_fused_update_cache(
                kv.k, k, kv.v, v, update_idxs_tensor=cur_pos, page_table=page_table
            )
        else:
            for t, cache in ((k, kv.k), (v, kv.v)):
                ttnn.experimental.paged_update_cache(
                    cache,
                    t,
                    update_idxs_tensor=cur_pos,
                    page_table=page_table,
                    **kv.update_args(),
                )
        k.deallocate(True)
        v.deallocate(True)

        g = self.ops.place.grid
        # A chunk reads whole page-table entries, so it must not run past the table.
        sliding_chunk = 128 if page_table.shape[-1] * kv.block_size % 128 == 0 else 64
        attn = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q,
            kv.k,
            kv.v,
            cur_pos_tensor=cur_pos,
            page_table_tensor=page_table,
            scale=1.0,
            sliding_window_size=s.window,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=g,
                q_chunk_size=32,
                k_chunk_size=sliding_chunk
                if s.sliding
                else 64,  # more overflows L1 at 512
                exp_approx_mode=False,
                # How a user's keys are split over cores changes the rounding, so it must not
                # depend on the batch size up to 4.
                max_cores_per_head_batch=g.x * g.y // (4 * s.n_kv),
            ),
            compute_kernel_config=HIFI3,
            memory_config=L1,
            **kv.sdpa_args(),
        )
        q.deallocate(True)
        out = concat_heads(self.ops.place, attn, s.n_q, batch)
        attn.deallocate(True)
        outs = self.ops.wo(out, self.wo_stream, tail, fetch=fetched(pre, self.wo_item))
        out.deallocate(True)
        return outs

"""Qwen4 QSA attention block in decode.

Each chip owns half of the query heads and one KV head. The QKV projection gives every chip the q, k
and v of its heads and the output gate of its query heads; the output projection adds the other
chip's partial sum, so the block output is whole on both chips.

The QSA indexer keeps the top 2048 tokens of a context in blocks of four, plus the tokens of the last,
partial block, so up to 2051 tokens it keeps all of them and the attention is dense. Longer contexts
need the indexer, which is not implemented yet.

Qwen4 rotates the pairs (i, i + 32) of the first 64 head dims, and the decode heads program rotates
the pairs (j, j + 128). The q and k weights and norms take their head dims in the order of
`head_order`, which leaves the scores unchanged, and the RoPE tables rotate pairs (j, j + 128), j < 32.
"""

import torch
import ttnn

from tt_models.models.gemma4.common import HIFI3, TILE, WeightLoader
from tt_models.models.gemma4.ops.dram_linear import DramLinear, linear_blocks
from tt_models.models.gemma4.ops.heads import concat_heads, qkv_heads
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.gemma4.ops.prefetch import Prefetcher
from tt_models.models.gemma4.ops.program import tile_rows
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.linear_attention import fetched
from tt_models.models.qwen4.ops.gate import gate

DENSE_TOKENS = 2051  # the indexer keeps every token up to here
K_CHUNK = 64  # keys per SDPA chunk


def head_order(dim: int, rotary: int) -> list[int]:
    """The checkpoint head dim of every device head dim: rotary pair (i, i + rotary / 2) goes to
    (i, i + dim / 2)."""
    half = rotary // 2
    return (
        list(range(half))
        + list(range(rotary, rotary + dim // 2 - half))
        + list(range(half, rotary))
        + list(range(dim // 2 + half, dim))
    )


def rope_tables(cfg, positions: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin [positions, head_dim] in the device head order, for text positions (equal
    temporal, height and width ids, where the interleaved M-RoPE is a plain RoPE)."""
    rope = cfg.rope_parameters
    dim = cfg.head_dim
    rotary = int(dim * rope["partial_rotary_factor"])
    half = rotary // 2
    inv_freq = 1.0 / (
        rope["rope_theta"] ** (torch.arange(0, rotary, 2).float() / rotary)
    )
    angle = torch.arange(positions).float()[:, None] * inv_freq[None]
    cos, sin = torch.ones(positions, dim), torch.zeros(positions, dim)
    for start in (0, dim // 2):
        cos[:, start : start + half] = angle.cos()
        sin[:, start : start + half] = angle.sin()
    return cos, sin


class AttentionOps:
    """The programs of the block, shared by all attention layers."""

    def __init__(self, place: Placement, cfg, dtype=ttnn.bfloat8_b):
        self.place = place
        tp = place.mesh.get_num_devices()
        self.n_q = cfg.num_attention_heads // tp
        self.n_kv = cfg.num_key_value_heads // tp
        self.dim = cfg.head_dim
        self.eps = cfg.rms_norm_eps
        H = cfg.hidden_size
        width = (2 * self.n_q + 2 * self.n_kv) * self.dim  # q, k, v, then the gate
        self.gate_first = (self.n_q + 2 * self.n_kv) * self.dim // TILE
        self.qkv = DramLinear(place, H, width, 8, dtype)
        self.wo = DramLinear(place, self.n_q * self.dim, H, 3, dtype, exchange=True)
        grid = place.grid
        self.sdpa_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid,
            q_chunk_size=32,
            k_chunk_size=K_CHUNK,
            exp_approx_mode=False,
            max_cores_per_head_batch=grid.x * grid.y // (4 * self.n_kv),
        )


class Attention:
    def __init__(
        self,
        loader: WeightLoader,
        weights: Weights,
        cfg,
        layer: str,
        key: str,
        ops: AttentionOps,
    ):
        self.ops = ops
        self.prefetcher: Prefetcher | None = None
        self.qkv_item = self.wo_item = None
        p = layer + "self_attn."
        chips = loader.tp
        H, dim = cfg.hidden_size, cfg.head_dim
        rotary = int(dim * cfg.rope_parameters["partial_rotary_factor"])
        order = head_order(dim, rotary)
        n_q, n_kv = ops.n_q, ops.n_kv

        def get(name):
            return weights.tensor(p + name)

        def qkv():
            q = get("q_proj.weight").view(-1, 2, dim, H)  # per head: q, then its gate
            query, gates = q[:, 0][:, order], q[:, 1]
            k = get("k_proj.weight").view(-1, dim, H)[:, order]
            v = get("v_proj.weight").view(-1, dim, H)
            per_chip = []
            for c in range(chips):
                qs, ks = slice(c * n_q, (c + 1) * n_q), slice(c * n_kv, (c + 1) * n_kv)
                rows = [query[qs], k[ks], v[ks], gates[qs]]
                per_chip.append(
                    torch.cat([r.reshape(-1, H) for r in rows]).T.contiguous()
                )
            return linear_blocks(per_chip, ops.qkv.cols)

        def wo():
            w = get("o_proj.weight")  # [H, heads * dim]
            step = n_q * dim
            per_chip = [
                w[:, c * step : (c + 1) * step].T.contiguous() for c in range(chips)
            ]
            return linear_blocks(per_chip, ops.wo.cols)

        def put(name, build, op):
            return loader.put(
                f"{key}.{name}",
                build,
                op.dtype,
                shard_dim=0,
                memory_config=op.memory_config(),
            )

        self.qkv = put("attn_qkv", qkv, ops.qkv)
        self.wo = put("attn_wo", wo, ops.wo)

        def gamma(name):
            g = 1.0 + get(name + ".weight").float()[order]
            return ttnn.from_torch(
                g.reshape(1, 1, 1, -1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=ops.place.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(ops.place.mesh),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.gamma_q, self.gamma_k = gamma("q_norm"), gamma("k_norm")

    def plan(self, prefetcher: Prefetcher):
        """Add the prefetched weights to the plan, in the order of their use."""
        self.prefetcher = prefetcher
        self.qkv_item = self.ops.qkv.prefetch(self.qkv, prefetcher)
        self.wo_item = self.ops.wo.prefetch(self.wo, prefetcher)

    def decode(
        self, x, rope, k_cache, v_cache, page_table, cur_pos, update_pos=None
    ) -> ttnn.Tensor:
        """x: the mixed block input as `row_tiles` of B rows -> the block output as `row_tiles`.

        rope: (cos table, sin table, table rows of the users), see `qkv_heads`. k_cache, v_cache:
        paged [blocks, KV heads per chip, block size, head dim]. page_table: int32 [B, width].
        cur_pos: int32 [B] positions, -1 for inactive rows. update_pos: the positions of the cache
        updates, one tensor per update: the cache update writes a row's whole tile, so rows of one
        sequence (the tokens of a draft) need updates of their own. By default `[cur_pos]`.
        """
        ops = self.ops
        place = ops.place
        rows = tile_rows(x)
        xqkv = ops.qkv(x, self.qkv, **fetched(self.prefetcher, self.qkv_item))
        q, k, v = qkv_heads(
            place,
            xqkv,
            ops.n_q,
            ops.n_kv,
            ops.dim,
            self.gamma_q,
            self.gamma_k,
            rope,
            ops.eps,
            raw_v=True,
        )
        for pos in update_pos or [cur_pos]:
            for t, cache in ((k, k_cache), (v, v_cache)):
                ttnn.experimental.paged_update_cache(
                    cache, t, update_idxs_tensor=pos, page_table=page_table
                )
        k.deallocate(True)
        v.deallocate(True)
        attn = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q,
            k_cache,
            v_cache,
            cur_pos_tensor=cur_pos,
            page_table_tensor=page_table,
            scale=ops.dim**-0.5,
            program_config=ops.sdpa_config,
            compute_kernel_config=HIFI3,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        q.deallocate(True)
        heads = concat_heads(place, attn, ops.n_q, rows)
        attn.deallocate(True)
        gated = gate(place, heads, xqkv, ops.gate_first)
        heads.deallocate(True)
        xqkv.deallocate(True)  # pyrefly: ignore [missing-attribute] - one tensor without a tail
        out = ops.wo(gated, self.wo, **fetched(self.prefetcher, self.wo_item))
        gated.deallocate(True)
        return out

"""Qwen4 QSA attention block.

Each chip owns half of the query heads and one KV head. The QKV projection gives every chip the q, k
and v of its heads and the output gate of its query heads; the output projection adds the other
chip's partial sum, so the block output is whole on both chips.

The QSA indexer keeps the top 2048 tokens of a context in groups of four, plus the tokens of the
last, partial group, so up to 2051 tokens it keeps all of them and the attention is dense. Its
projection shares the QKV program (both chips compute all of it), and its keys live in a paged cache
next to the KV cache, two blocks to a tile row, with each lane's raw keys in a ring of its own
(`ops/qsa.py`). Every step updates that cache; a step whose rows reach past
`DENSE_TOKENS` positions (`AttentionOps.sparse`) scores the groups, gathers the K and V of the
selected ones into compact caches and attends to those.

Qwen4 rotates the pairs (i, i + 32) of the first 64 head dims, and the decode heads program rotates
the pairs (j, j + 128). The q and k weights and norms take their head dims in the order of
`head_order`, which leaves the scores unchanged, and the RoPE tables rotate pairs (j, j + 128), j < 32.

Prefill attends with ttnn's chunked SDPA, whose chunks start on the 64-token grid. A pass that
starts inside a block puts the block's earlier rows before its own, with their K and V from the
cache, and drops their outputs. A pass also writes the indexer keys of the groups it completes and
the raw keys of its last, incomplete group; a pass that reaches past `DENSE_TOKENS` scores and
selects groups like the decode steps, then attends sparsely: each tile row of 32 rows reads only
the key tiles that its rows selected (`_sparse_prefill`, `qsa.attend`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import ttnn

from tt_models.common.device import HIFI2, HIFI3, TILE, WeightLoader
from tt_models.common.ops.dram_linear import DramLinear, linear_blocks
from tt_models.common.ops.heads import concat_heads, qkv_heads
from tt_models.common.ops.pair_reduce import pair_reduce
from tt_models.common.ops.prefetch import fetched
from tt_models.common.ops.program import grid_cores, tile_rows
from tt_models.common.ops.rope import apply_rope
from tt_models.models.qwen4.ops import qsa
from tt_models.models.qwen4.ops.kv_cache import fill_kv, shift_rows, write_kv
from tt_models.models.qwen4.ops.pages import PageGather, plain_linear

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from tt_models.common.ops.placement import Placement
    from tt_models.common.ops.prefetch import Item, Prefetcher
    from tt_models.models.qwen4.checkpoint import Weights
    from tt_models.models.qwen4.model import Step


type KVCache = tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]

DENSE_TOKENS = 2051  # the indexer keeps every token up to here
HIFI4 = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False
)
K_CHUNK = 64  # keys per SDPA chunk
BLOCK = 64  # positions per paged cache block
CHUNK_BYTES = 24 << 20  # the scores of a sparse prefill chunk of rows
GRID = 64  # prefill chunks start on this grid of positions: chunked SDPA's key chunk


@dataclass
class PrefillRows:
    """The positions of a prefill pass: T rows from `first`, padded at the end, of which the
    attention sees them after `lead` rows that start a block (`first - lead` is on `GRID`)."""

    first: int
    lead: int
    cos: ttnn.Tensor  # [1, 1, T, dim] TILE, the rows' RoPE tables
    sin: ttnn.Tensor
    page_table: ttnn.Tensor  # int32 [1, width], the sequence's blocks
    start: ttnn.Tensor  # int32 [1]: first - lead
    count: int  # the rows that hold tokens
    blocks: list[int]  # the sequence's blocks, as page_table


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


def rope_rows(
    cfg: Qwen4ExpTextConfig, positions: torch.Tensor, dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin [len(positions), dim] in the device head order of `head_order(dim, rotary)`,
    for text positions (equal temporal, height and width ids, where the interleaved M-RoPE is a
    plain RoPE). The QSA indexer's heads (dim 128) rotate the same dims as the attention heads."""
    rope = cfg.rope_parameters
    assert rope is not None
    assert rope["partial_rotary_factor"] is not None
    assert rope["rope_theta"] is not None
    rotary = int(cfg.head_dim * rope["partial_rotary_factor"])
    half = rotary // 2
    inv_freq = 1.0 / (
        rope["rope_theta"] ** (torch.arange(0, rotary, 2).float() / rotary)
    )
    angle = positions.float()[:, None] * inv_freq[None]
    n = len(positions)
    cos, sin = torch.ones(n, dim), torch.zeros(n, dim)
    for start in (0, dim // 2):
        cos[:, start : start + half] = angle.cos()
        sin[:, start : start + half] = angle.sin()
    return cos, sin


class AttentionOps:
    """The programs of the block, shared by all attention layers."""

    def __init__(
        self,
        place: Placement,
        cfg: Qwen4ExpTextConfig,
        dtype: ttnn.DataType = ttnn.bfloat8_b,
    ):
        self.place = place
        tp = place.mesh.get_num_devices()
        self.n_q = cfg.num_attention_heads // tp
        self.n_kv = cfg.num_key_value_heads // tp
        self.dim = cfg.head_dim
        self.eps = cfg.rms_norm_eps
        self.kv_dtypes = (ttnn.bfloat16, ttnn.bfloat16)  # of the paged k and v caches
        self.idx_dtype = ttnn.bfloat16  # of the paged indexer cache
        H = cfg.hidden_size
        assert cfg.indexer_n_heads is not None
        assert cfg.indexer_head_dim is not None
        assert cfg.indexer_budget is not None
        self.idx_heads = cfg.indexer_n_heads
        self.idx_dim = cfg.indexer_head_dim
        assert self.idx_dim == qsa.KEY_DIM
        assert cfg.indexer_kv_heads == 1
        assert cfg.indexer_compress_ratio == qsa.GROUP
        self.topk = cfg.indexer_budget // qsa.GROUP
        heads = (2 * self.n_q + 2 * self.n_kv) * self.dim  # q, k, v, then the gate
        self.gate_first = (self.n_q + 2 * self.n_kv) * self.dim // TILE
        self.idx_first = heads // TILE  # then the indexer's query heads and raw key
        width = heads + (self.idx_heads + 1) * self.idx_dim
        self.qkv = DramLinear(place, H, width, 8, dtype)
        # Graphs built while set select the tokens of long contexts (see the module docstring).
        self.sparse = False
        self.sums = {}  # by rows: the 0/1 matrix that sums the indexer heads of each row
        self.queries = {}  # by rows: the indexer queries, see `index_queries`
        self.wo = DramLinear(place, self.n_q * self.dim, H, 3, dtype, exchange=True)

        def plain(op: DramLinear):
            pages = plain_linear(op.k_t * TILE, op.n, op.cols)
            shape = [1, 1, op.k_t * TILE, pages.shape[1] * TILE]
            return PageGather(place.mesh, pages, shape=shape)

        self.plain_qkv, self.plain_wo = plain(self.qkv), plain(self.wo)
        self.prefill_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=place.grid,
            q_chunk_size=TILE,
            k_chunk_size=GRID,
            exp_approx_mode=False,
        )
        grid = place.grid
        self.sdpa_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid,
            q_chunk_size=32,
            k_chunk_size=K_CHUNK,
            exp_approx_mode=False,
            max_cores_per_head_batch=grid.x * grid.y // (4 * self.n_kv),
        )

    def key_staging(self) -> ttnn.Tensor:
        """The decode steps' indexer keys on their way to a cache of another type than BF16
        (`qsa.indexer_compress`) [32, 128]; the layers share it, allocated before any capture."""
        if not hasattr(self, "_staging"):
            self._staging = ttnn.from_torch(
                torch.zeros(1, 1, TILE, self.idx_dim),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.place.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.place.mesh),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self._staging

    def index_queries(self, rows: int) -> ttnn.Tensor:
        """The indexer queries of `rows` decode rows [1, 1, 4 rows (to a tile), 128], rows 4 r + h.
        The padding rows stay zero, because the head sums multiply them by zero and a NaN of
        uninitialized memory would spread. The layers share it, and steps allocate it before any
        capture."""
        if rows not in self.queries:
            q_rows = -(-self.idx_heads * rows // TILE) * TILE
            self.queries[rows] = ttnn.from_torch(
                torch.zeros(1, 1, q_rows, self.idx_dim),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.place.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.place.mesh),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self.queries[rows]

    def head_sums(self, rows: int) -> ttnn.Tensor:
        """[32, 4 rows (to a tile)] with ones at (r, 4 r + h): the sum of a row's head scores. Steps
        allocate it before any capture."""
        if rows not in self.sums:
            q_rows = -(-self.idx_heads * rows // TILE) * TILE
            m = torch.zeros(1, 1, TILE, q_rows)
            for r in range(rows):
                m[0, 0, r, self.idx_heads * r : self.idx_heads * (r + 1)] = 1.0
            self.sums[rows] = ttnn.from_torch(
                m,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.place.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.place.mesh),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self.sums[rows]


class Attention:
    def __init__(
        self,
        loader: WeightLoader,
        weights: Weights,
        cfg: Qwen4ExpTextConfig,
        layer: str,
        key: str,
        ops: AttentionOps,
    ):
        self.ops = ops
        self.cfg = cfg
        self.prefetcher: Prefetcher | None = None
        self.qkv_item: Item | None = None
        self.wo_item: Item | None = None
        p = layer + "self_attn."
        chips = loader.tp
        H, dim = cfg.hidden_size, cfg.head_dim
        assert cfg.rope_parameters is not None
        assert cfg.rope_parameters["partial_rotary_factor"] is not None
        rotary = int(dim * cfg.rope_parameters["partial_rotary_factor"])
        order = head_order(dim, rotary)
        n_q, n_kv = ops.n_q, ops.n_kv

        def get(name: str):
            return weights.tensor(p + name)

        idx_order = head_order(ops.idx_dim, rotary)

        def qkv():
            q = get("q_proj.weight").view(-1, 2, dim, H)  # per head: q, then its gate
            query, gates = q[:, 0][:, order], q[:, 1]
            k = get("k_proj.weight").view(-1, dim, H)[:, order]
            v = get("v_proj.weight").view(-1, dim, H)
            # the indexer's query heads and raw key, on both chips
            index = get("indexer.index_qk_proj.weight").view(-1, ops.idx_dim, H)
            index = index[:, idx_order]
            per_chip = []
            for c in range(chips):
                qs, ks = slice(c * n_q, (c + 1) * n_q), slice(c * n_kv, (c + 1) * n_kv)
                rows = [query[qs], k[ks], v[ks], gates[qs], index]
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

        def put(name: str, build: Callable[[], torch.Tensor], op: DramLinear):
            return loader.put(
                f"{key}.{name}",
                build,
                op.dtype,
                shard_dim=0,
                memory_config=op.memory_config(),
            )

        self.qkv = put("attn_qkvi", qkv, ops.qkv)
        self.wo = put("attn_wo", wo, ops.wo)

        def gamma(name: str, order: list[int] = order):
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
        self.idx_gq = gamma("indexer.q_layernorm", idx_order)
        self.idx_gk = gamma("indexer.k_layernorm", idx_order)

    def ring(self) -> ttnn.Tensor:
        """A lane's raw-key ring of the indexer (see `qsa`)."""
        return ttnn.zeros(
            (1, 1, TILE, self.ops.idx_dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.ops.place.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def plan(self, prefetcher: Prefetcher):
        """Add the prefetched weights to the plan, in the order of their use."""
        self.prefetcher = prefetcher
        self.qkv_item = self.ops.qkv.prefetch(self.qkv, prefetcher)
        self.wo_item = self.ops.wo.prefetch(self.wo, prefetcher)

    def decode(
        self,
        x: ttnn.Tensor,
        step: Step,
        kv: KVCache,
        rings: list[ttnn.Tensor],
    ) -> ttnn.Tensor:
        """x: the mixed block input as `row_tiles` of B rows -> the block output as `row_tiles`.

        step: the step's inputs (`model.Step`): the RoPE rows, the int32 positions `cur_pos` (-1 for
        inactive rows), the page table [B, width] of every row's lane and `lane_table`, that of
        every lane. kv: the paged (k, v, indexer) caches, k and v [blocks, KV heads per chip, block
        size, head dim]. rings: the raw-key ring of each lane (`ring`).
        """
        ops = self.ops
        place = ops.place
        k_cache, v_cache, idx_cache = kv
        rows = tile_rows(x)
        cur_pos, page_table = step.cur_pos, step.page_table
        xqkv = ops.qkv(x, self.qkv, fetch=fetched(self.prefetcher, self.qkv_item))
        q, k, v = qkv_heads(
            place,
            xqkv,
            ops.n_q,
            ops.n_kv,
            ops.dim,
            self.gamma_q,
            self.gamma_k,
            step.rope,
            ops.eps,
            raw_v=True,
            user_rows=step.rows,
        )
        iq = ops.index_queries(rows)
        qsa.indexer_heads(
            place,
            xqkv,
            ops.idx_first,
            self.idx_gq,
            step.idx_rope,
            cur_pos,
            rings,
            step.rows,
            iq,
            ops.idx_heads,
            ops.eps,
        )
        # the rows of a lane may share a cache tile, so one core writes all of them
        if k_cache.dtype == v_cache.dtype:
            ttnn.experimental.paged_fused_update_cache(
                k_cache,
                k,
                v_cache,
                v,
                update_idxs_tensor=cur_pos,
                page_table=step.lane_table,
                rows_per_user=step.rows,
            )
        else:  # the fused update packs both caches in the type of the first
            write_kv(place, k, v, k_cache, v_cache, cur_pos, step.lane_table, step.rows)
        k.deallocate(True)
        v.deallocate(True)
        qsa.indexer_compress(
            place,
            rows,
            self.idx_gk,
            step.group_rope,
            cur_pos,
            page_table,
            idx_cache,
            rings,
            step.rows,
            ops.eps,
            ops.key_staging() if idx_cache.dtype != ttnn.bfloat16 else None,
        )
        if ops.sparse:
            attn = self._sparse(q, iq, kv, step, rows)
        else:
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
        gated = concat_heads(place, attn, ops.n_q, rows, xqkv, ops.gate_first)
        attn.deallocate(True)
        xqkv.deallocate(True)
        out = ops.wo(gated, self.wo, fetch=fetched(self.prefetcher, self.wo_item))
        gated.deallocate(True)
        return out

    def _sparse(
        self,
        q: ttnn.Tensor,
        iq: ttnn.Tensor,
        kv: KVCache,
        step: Step,
        rows: int,
    ) -> ttnn.Tensor:
        """The attention of the decode rows to the tokens the indexer selects (`qsa`): the scores of
        every lane's groups, the top groups of every row, their K and V in compact caches."""
        ops = self.ops
        place = ops.place
        mesh = place.mesh
        k_cache, v_cache, idx_cache = kv
        lanes, per_lane = step.lanes, step.rows
        blocks = step.blocks
        dram = ttnn.DRAM_MEMORY_CONFIG
        cores = place.cores(place.grid.x * place.grid.y)

        def alloc(
            shape: Sequence[int],
            dtype: ttnn.DataType,
            layout: ttnn.Layout = ttnn.TILE_LAYOUT,
        ):
            return ttnn.allocate_tensor_on_device(
                ttnn.Shape(shape), dtype, layout, mesh, dram
            )

        # the head-summed scores of the visible blocks of every lane, from the paged indexer cache
        sums = alloc(qsa.score_pages(rows, blocks), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
        qsa.score(
            cores,
            iq,
            idx_cache,
            ops.head_sums(rows),
            step.page_table,
            step.cur_pos,
            sums,
            lanes,
            per_lane,
            blocks,
        )
        per_row = len(cores) // rows
        sel = alloc(
            [rows, per_row * qsa.seg_ints(ops.topk)], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
        )
        qsa.select(
            mesh,
            cores[: per_row * rows],
            sums,
            step.cur_pos,
            sel,
            rows,
            blocks,
            ops.topk,
        )
        sums.deallocate(True)
        compact = -(-(qsa.GROUP * (ops.topk + 1)) // K_CHUNK) * K_CHUNK
        kc = alloc([rows, ops.n_kv, compact, ops.dim], k_cache.dtype)
        vc = alloc([rows, ops.n_kv, compact, ops.dim], v_cache.dtype)
        cpos = alloc([rows], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        qsa.gather_kv(
            cores[: (len(cores) // rows) * rows],
            k_cache,
            v_cache,
            sel,
            step.page_table,
            step.cur_pos,
            kc,
            vc,
            cpos,
            rows,
            ops.topk,
            K_CHUNK,
        )
        sel.deallocate(True)
        attn = ttnn.transformer.scaled_dot_product_attention_decode(
            q,
            kc,
            vc,
            cur_pos_tensor=cpos,
            scale=ops.dim**-0.5,
            program_config=ops.sdpa_config,
            compute_kernel_config=HIFI3,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        for t in (kc, vc, cpos):
            t.deallocate(True)
        return attn

    def project(self, x: ttnn.Tensor, rows: PrefillRows):
        """q [1, n_q, T, dim], k and v [1, n_kv, T, dim] of the mixed block input [1, 1, T, H]
        (normed and rotated), the output gates [1, 1, T, n_q * dim] and the indexer's columns
        [1, 1, T, (heads + 1) * 128]: its query heads, then its raw key."""
        ops = self.ops
        n_q, n_kv, dim = ops.n_q, ops.n_kv, ops.dim
        T = x.shape[2]
        w = ops.plain_qkv(self.qkv)
        xqkv = ttnn.linear(x, w, compute_kernel_config=HIFI2)
        w.deallocate(True)
        heads = (n_q + 2 * n_kv) * dim
        qkv = ttnn.slice(xqkv, [0, 0, 0, 0], [1, 1, T, heads])
        gate = ttnn.slice(xqkv, [0, 0, 0, heads], [1, 1, T, heads + n_q * dim])
        first = ops.idx_first * TILE
        idx = ttnn.slice(
            xqkv, [0, 0, 0, first], [1, 1, T, first + (ops.idx_heads + 1) * ops.idx_dim]
        )
        xqkv.deallocate(True)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=n_q, num_kv_heads=n_kv, transpose_k_heads=False
        )
        qkv.deallocate(True)

        def norm_rope(t: ttnn.Tensor, gamma: ttnn.Tensor):
            normed = ttnn.multiply(ttnn.rms_norm(t, epsilon=ops.eps), gamma)
            return apply_rope(normed, rows.cos, rows.sin)

        return norm_rope(q, self.gamma_q), norm_rope(k, self.gamma_k), v, gate, idx

    def _index_fill(
        self, idx: ttnn.Tensor, cache: ttnn.Tensor, ring: ttnn.Tensor, rows: PrefillRows
    ):
        """Write the keys of the groups the pass completes to the indexer cache and the raw keys
        of its last, incomplete group to the lane's ring (see `qsa`). A group that starts before
        the pass takes its first raw keys from the ring. idx: `project`'s indexer columns."""
        ops = self.ops
        mesh = ops.place.mesh
        D, group = ops.idx_dim, qsa.GROUP
        T = idx.shape[2]
        first, end = rows.first, rows.first + rows.count
        raw = ttnn.slice(
            idx, [0, 0, 0, ops.idx_heads * D], [1, 1, T, (ops.idx_heads + 1) * D]
        )
        start, stop = first // group, end // group  # the groups the pass completes

        def put(t: ttnn.Tensor):
            return ttnn.from_torch(
                t,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        if stop > start:
            n = stop - start
            # the most groups a pass of T rows completes, so that the shapes depend on T only
            padded = -(-(T // group + 1) // TILE) * TILE
            before = first - group * start  # raw keys of the first group in the ring
            pool = torch.zeros(1, 1, padded, TILE * bool(before) + T)
            for i in range(n):
                for t in range(group * (start + i), group * (start + i + 1)):
                    col = (
                        t - first + TILE * bool(before)
                        if t >= first
                        else qsa.SLOTS + t % qsa.SLOTS
                    )
                    pool[0, 0, i, col] = 1.0 / group
            src = raw
            if before:
                src = ttnn.concat([ring, raw], dim=2)
            weights = put(pool)
            pooled = ttnn.matmul(
                weights, src, dtype=ttnn.bfloat16, compute_kernel_config=HIFI4
            )
            weights.deallocate(True)
            if before:
                src.deallocate(True)
            normed = ttnn.multiply(ttnn.rms_norm(pooled, epsilon=ops.eps), self.idx_gk)
            pooled.deallocate(True)
            cos, sin = (
                put(t.reshape(1, 1, padded, D))
                for t in rope_rows(
                    self.cfg, group * torch.arange(start, start + padded), D
                )
            )
            keys = apply_rope(normed, cos, sin)
            for t in (normed, cos, sin):
                t.deallocate(True)
            slots = [
                qsa.cache_row(rows.blocks[g // qsa.SLOTS], g % qsa.SLOTS)
                for g in range(start, stop)
            ]
            qsa.write_rows(mesh, keys, slots + [-1] * (padded - n), cache)
            keys.deallocate(True)
        tail = range(max(group * stop, first), end)
        if tail:
            targets = [-1] * T
            for p in tail:
                targets[p - first] = qsa.SLOTS + p % qsa.SLOTS
            qsa.write_rows(mesh, raw, targets, ring)
        raw.deallocate(True)

    def _index_queries(self, idx: ttnn.Tensor, rows: PrefillRows) -> ttnn.Tensor:
        """The normed, rotated indexer queries of a pass [1, heads, T, 128]."""
        ops = self.ops
        mesh = ops.place.mesh
        T, D, heads = idx.shape[2], ops.idx_dim, ops.idx_heads
        q = ttnn.slice(idx, [0, 0, 0, 0], [1, 1, T, heads * D])
        q = ttnn.reshape(ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT), [1, T, heads, D])
        q = ttnn.to_layout(ttnn.permute(q, (0, 2, 1, 3)), ttnn.TILE_LAYOUT)
        normed = ttnn.multiply(ttnn.rms_norm(q, epsilon=ops.eps), self.idx_gq)
        q.deallocate(True)
        positions = torch.arange(rows.first, rows.first + T)
        cos, sin = (
            ttnn.from_torch(
                t.reshape(1, 1, T, D),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for t in rope_rows(self.cfg, positions, D)
        )
        out = apply_rope(normed, cos, sin)
        for t in (normed, cos, sin):
            t.deallocate(True)
        return out

    def _sparse_prefill(
        self,
        q: ttnn.Tensor,
        iq: ttnn.Tensor,
        kv: KVCache,
        rows: PrefillRows,
    ) -> ttnn.Tensor:
        """The attention of the pass's rows q [1, n_q, T, dim] to the tokens the indexer selects
        -> [1, 1, T, n_q * dim]. In chunks of rows: their scores of every group
        (`qsa.prefill_scores`) and their top groups (`select`); then `qsa.attend`, which reads
        only the key tiles of each tile row's selections from the paged caches."""
        ops = self.ops
        place = ops.place
        mesh = place.mesh
        k_cache, v_cache, idx_cache = kv
        T, n_q, dim = q.shape[2], ops.n_q, ops.dim
        first, n = rows.first, rows.count
        dram = ttnn.DRAM_MEMORY_CONFIG
        cores = grid_cores(mesh)  # a pass leaves the prefetcher's columns idle
        groups = (first + n) // qsa.GROUP  # the most any row sees
        G = -(-groups // TILE) * TILE
        assert T % TILE == 0
        assert n <= T
        # rows per score chunk: its scores under CHUNK_BYTES, a tile row per core at most; by the
        # groups rounded up as `prefill_select` does, so that few contexts get programs of their own.
        # A multiple of the select's RISCs (two per core) when one fits, so that each takes as
        # many rows.
        top = -(-G // qsa.SELECT_GROUPS) * qsa.SELECT_GROUPS
        fit = min(T, len(cores) * TILE, CHUNK_BYTES // (top * 4))
        risc = 2 * len(cores)
        R = fit // risc * risc if fit >= risc else max(TILE, fit // TILE * TILE)

        def alloc(
            shape: Sequence[int],
            dtype: ttnn.DataType,
            layout: ttnn.Layout = ttnn.TILE_LAYOUT,
        ):
            return ttnn.allocate_tensor_on_device(
                ttnn.Shape(shape), dtype, layout, mesh, dram
            )

        sel = alloc([T, qsa.seg_ints(ops.topk)], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        for c in range(0, T, R):
            sums = alloc([min(R, T - c), G], ttnn.float32)
            qsa.prefill_scores(cores, iq, idx_cache, rows.page_table, sums, c, groups)
            qsa.prefill_select(cores, sums, sel, first, n, c, ops.topk)
            sums.deallocate(True)
        out = alloc([1, 1, T, n_q * dim], ttnn.bfloat16)
        qsa.attend(
            cores,
            q,
            k_cache,
            v_cache,
            rows.page_table,
            sel,
            out,
            first,
            n,
            dim**-0.5,
        )
        sel.deallocate(True)
        return out

    def fill(
        self,
        x: ttnn.Tensor,
        kv: KVCache,
        rows: PrefillRows,
        ring: ttnn.Tensor,
    ):
        """Only write the K and V of the rows of x [1, 1, T, H] to the caches."""
        k_cache, v_cache, idx_cache = kv
        q, k, v, gate, idx = self.project(x, rows)
        q.deallocate(True)
        gate.deallocate(True)
        _fill(k_cache, k, rows)
        _fill(v_cache, v, rows)
        self._index_fill(idx, idx_cache, ring, rows)
        idx.deallocate(True)

    def prefill(
        self,
        x: ttnn.Tensor,
        kv: KVCache,
        rows: PrefillRows,
        ring: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """x: the mixed block input [1, 1, T, H] -> the block output, on both chips. Writes the K
        and V of the rows to the caches; ring: the lane's raw-key ring."""
        k_cache, v_cache, idx_cache = kv
        ops = self.ops
        T, lead = x.shape[2], rows.lead
        q, k, v, gate, idx = self.project(x, rows)
        _fill(k_cache, k, rows)
        _fill(v_cache, v, rows)
        self._index_fill(idx, idx_cache, ring, rows)
        if rows.first + rows.count > DENSE_TOKENS:
            iq = self._index_queries(idx, rows)
            idx.deallocate(True)
            out = self._sparse_prefill(q, iq, kv, rows)
            iq.deallocate(True)
            q.deallocate(True)
            return self._output(out, gate, T)
        idx.deallocate(True)
        cores = grid_cores(ops.place.mesh)
        if lead:
            q = _shift(cores, q, T + GRID, 0, lead, T)
        attn = ttnn.transformer.chunked_scaled_dot_product_attention(
            input_tensor_q=q,
            input_tensor_k=k_cache,
            input_tensor_v=v_cache,
            page_table_tensor=rows.page_table,
            chunk_start_idx_tensor=rows.start,
            scale=ops.dim**-0.5,
            program_config=ops.prefill_config,
            compute_kernel_config=HIFI3,
        )
        q.deallocate(True)
        if lead:
            attn = _shift(cores, attn, T, lead, 0, T)
        out = ttnn.experimental.nlp_concat_heads(attn)
        attn.deallocate(True)
        return self._output(out, gate, T)

    def _output(self, out: ttnn.Tensor, gate: ttnn.Tensor, rows: int) -> ttnn.Tensor:
        """The gated output projection of the attention [1, 1, rows, n_q * dim], on both chips."""
        ops = self.ops
        gated = ttnn.multiply(out, ttnn.sigmoid(gate))
        out.deallocate(True)
        gate.deallocate(True)
        w = ops.plain_wo(self.wo)
        out = ttnn.linear(gated, w, compute_kernel_config=HIFI2)
        w.deallocate(True)
        out = ttnn.slice(out, [0, 0, 0, 0], [1, 1, rows, ops.wo.n])
        return pair_reduce(ops.place, out)


def _fill(cache: ttnn.Tensor, t: ttnn.Tensor, rows: PrefillRows):
    """Write the [1, 1, T, dim] K or V rows of a pass to their positions in the cache; t is freed."""
    mesh = t.device()
    if t.memory_config().buffer_type != ttnn.BufferType.DRAM:
        moved = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
        t.deallocate(True)
        t = moved
    fill_kv(grid_cores(mesh), t, cache, rows.page_table, rows.first, rows.count)
    t.deallocate(True)


def _shift(
    cores: list[ttnn.CoreCoord],
    t: ttnn.Tensor,
    rows: int,
    src0: int,
    dst0: int,
    count: int,
) -> ttnn.Tensor:
    """`shift_rows` of a [1, heads, R, dim] TILE tensor, which is freed, to `rows` rows (TILE)."""
    rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    t.deallocate(True)
    out = shift_rows(cores, rm, rows, src0, dst0, count)
    rm.deallocate(True)
    tiled = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
    out.deallocate(True)
    return tiled

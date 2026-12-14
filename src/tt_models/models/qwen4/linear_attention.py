"""Qwen4 Gated DeltaNet block: input projection, GDN core, output projection.

Each chip owns half of the key and value heads. The input projection gives every chip the q, k, v,
z, a and b columns of its heads (the layout of `GatedDeltaNet`), and the output projection adds the
other chip's partial sum, so the block output is whole on both chips.

Prefill runs TTNN ops on [1, 1, T, *] rows and ttnn's chunked gated delta rule, and reads and writes
the decode program's cache (`GdnCache`) through page gathers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import ttnn

from tt_models.common.device import HIFI2, HIFI3, TILE, WeightLoader
from tt_models.common.ops.dram_linear import DramLinear, linear_blocks
from tt_models.common.ops.pair_reduce import pair_reduce
from tt_models.common.ops.prefetch import fetched
from tt_models.models.qwen4.ops.conv import causal_conv, shift_tiles, tap_tiles
from tt_models.models.qwen4.ops.gdn import CH, DIM, S_T, GatedDeltaNet, GdnCache
from tt_models.models.qwen4.ops.mix_prefill import mix_norm, selector
from tt_models.models.qwen4.ops.pages import PageGather, plain_linear

if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from tt_models.common.ops.placement import Placement
    from tt_models.common.ops.prefetch import Item, Prefetcher
    from tt_models.models.qwen4.checkpoint import Weights


STEP_ROWS = (1, 2, 4, 8)  # step sizes with convolution weights on the device


class LinearAttentionOps:
    """The programs of the block, shared by all GDN layers."""

    def __init__(
        self,
        place: Placement,
        cfg: Qwen4ExpTextConfig,
        dtype: ttnn.DataType = ttnn.bfloat8_b,
    ):
        self.place = place
        self.gdn = GatedDeltaNet(
            place,
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.rms_norm_eps,
        )
        H = cfg.hidden_size
        tp = place.mesh.get_num_devices()
        # 193 tiles in blocks of 8, as many as dest holds; bank 0 streams a third block
        self.in_proj = DramLinear(place, H, self.gdn.proj_tiles * TILE, 8, dtype)
        value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        self.out_proj = DramLinear(place, value_dim // tp, H, 3, dtype, exchange=True)
        self.prefill = GdnPrefill(place.mesh, self.gdn, self.in_proj, self.out_proj)


class GdnPrefill:
    """The page gathers of prefill: plain projections, and the cache's conv history and states."""

    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        gdn: GatedDeltaNet,
        in_proj: DramLinear,
        out_proj: DramLinear,
    ):
        def linear(op: DramLinear):
            pages = plain_linear(op.k_t * TILE, op.n, op.cols)
            return PageGather(
                mesh, pages, shape=[1, 1, op.k_t * TILE, pages.shape[1] * TILE]
            )

        self.in_proj, self.out_proj = linear(in_proj), linear(out_proj)
        self.out_cols = out_proj.n
        # The conv channels of the plain rows: q and k of the chip's key heads, then its v heads.
        # Head h reads q and k of key head h // group, then its own v (`proj_page` of the kernel).
        kh, hv, group = gdn.kh, gdn.hv, gdn.group
        d_t = DIM // TILE
        heads = gdn.head_pages(CH)  # [hv, CH]
        plain = [int(heads[h * group, c]) for h in range(kh) for c in range(d_t)]
        plain += [int(heads[h * group, d_t + c]) for h in range(kh) for c in range(d_t)]
        plain += [int(heads[h, 2 * d_t + c]) for h in range(hv) for c in range(d_t)]
        self.channels = len(plain) * TILE
        self.read_hist = PageGather(
            mesh, torch.tensor(plain), shape=[1, 1, TILE, self.channels]
        )
        dst = heads.reshape(-1)
        src = []
        for h in range(hv):
            k = h // group
            for c in range(CH):
                if c < 2 * d_t:
                    src.append(c // d_t * kh * d_t + k * d_t + c % d_t)
                else:
                    src.append(2 * kh * d_t + h * d_t + c - 2 * d_t)
        self.write_hist = PageGather(mesh, torch.tensor(src), dst)
        states = gdn.head_pages(S_T).reshape(-1)
        self.read_state = PageGather(mesh, states, shape=[1, hv, DIM, DIM])
        self.write_state = PageGather(mesh, torch.arange(states.numel()), states)
        self.shifts = ttnn.from_torch(
            shift_tiles(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.chunk_consts = chunk_constants(mesh)
        self.row_sum = selector(mesh)  # mix_norm's row-sum tile


def chunk_constants(mesh: ttnn.MeshDevice, chunk: int = 32) -> dict[str, ttnn.Tensor]:
    """The constant tiles of `chunk_gated_delta_rule`, which otherwise uploads them on every call,
    and an upload cannot be part of a trace: eye, lower triangle and ones of the chunk, and the
    three 16x16 quadrant masks of a tile (top-left, bottom-right, bottom-left)."""
    q = torch.zeros(TILE, 3 * TILE)
    half = TILE // 2
    q[:half, :half] = 1.0
    q[half:, TILE + half :] = 1.0
    q[half:, 2 * TILE : 2 * TILE + half] = 1.0
    tensors = {
        "eye": torch.eye(chunk),
        "tril": torch.tril(torch.ones(chunk, chunk)),
        "ones": torch.ones(chunk, chunk),
        "masks": q,
    }
    return {
        name: ttnn.from_torch(
            t.reshape(1, 1, *t.shape),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for name, t in tensors.items()
    }


class LinearAttention:
    def __init__(
        self,
        loader: WeightLoader,
        weights: Weights,
        layer: str,
        key: str,
        ops: LinearAttentionOps,
    ):
        self.ops = ops
        self.prefetcher: Prefetcher | None = None
        self.in_item: Item | None = None
        self.out_item: Item | None = None
        gdn = ops.gdn
        p = layer + "linear_attn."
        chips = loader.tp

        def get(name: str):
            return weights.tensor(p + name)

        def in_proj():
            qkv, z = get("in_proj_qkv.weight"), get("in_proj_z.weight")
            a, b = get("in_proj_a.weight"), get("in_proj_b.weight")
            key_dim = gdn.kh * chips * DIM
            per_chip = []
            for c in range(chips):
                q = slice(c * gdn.kh * DIM, (c + 1) * gdn.kh * DIM)
                v = slice(c * gdn.hv * DIM, (c + 1) * gdn.hv * DIM)
                heads = slice(c * gdn.hv, (c + 1) * gdn.hv)
                ab = torch.zeros(TILE, qkv.shape[1], dtype=qkv.dtype)
                ab[: gdn.hv], ab[gdn.hv : 2 * gdn.hv] = a[heads], b[heads]
                rows = [
                    qkv[q],
                    qkv[key_dim:][q],
                    qkv[2 * key_dim :][v],
                    z[v],
                    ab,
                ]
                per_chip.append(torch.cat(rows).T.contiguous())
            return linear_blocks(per_chip, ops.in_proj.cols)

        def out_proj():
            w = get("out_proj.weight")  # [H, value_dim]
            step = w.shape[1] // chips
            per_chip = [
                w[:, c * step : (c + 1) * step].T.contiguous() for c in range(chips)
            ]
            return linear_blocks(per_chip, ops.out_proj.cols)

        def put(name: str, build: Callable[[], torch.Tensor], op: DramLinear):
            return loader.put(
                f"{key}.{name}",
                build,
                op.dtype,
                shard_dim=0,
                memory_config=op.memory_config(),
            )

        self.in_proj = put("gdn_in_proj", in_proj, ops.in_proj)
        self.out_proj = put("gdn_out_proj", out_proj, ops.out_proj)
        self.core = gdn.upload(
            get("conv1d.weight"),
            get("A_log"),
            get("dt_bias"),
            get("norm.weight"),
            rows=STEP_ROWS,
        )

        # Prefill: the conv taps of the plain channels (`tap_tiles`), the gate constants of the
        # chip's heads in the columns of a (dt_bias, -exp(A_log)), and the norm weight.
        def per_chip(build: Callable[[int], torch.Tensor]):
            return torch.stack([build(c) for c in range(chips)])[:, None]

        def taps(c: int):
            w = get("conv1d.weight")[:, 0, :].float()  # [channels, taps]
            key_dim = gdn.kh * chips * DIM
            q = slice(c * gdn.kh * DIM, (c + 1) * gdn.kh * DIM)
            v = slice(c * gdn.hv * DIM, (c + 1) * gdn.hv * DIM)
            return tap_tiles(torch.cat([w[q], w[key_dim:][q], w[2 * key_dim :][v]]).T)

        def gates(c: int):
            heads = slice(c * gdn.hv, (c + 1) * gdn.hv)
            rows = torch.zeros(2, TILE)
            rows[0, : gdn.hv] = get("dt_bias")[heads].float()
            rows[1, : gdn.hv] = -get("A_log")[heads].float().exp()
            return rows

        def put_rows(
            name: str, build: Callable[[int], torch.Tensor], dtype: ttnn.DataType
        ):
            return loader.put(
                f"{key}.{name}", lambda: per_chip(build), dtype, shard_dim=0
            )

        self.taps = put_rows("gdn_conv_taps", taps, ttnn.bfloat16)
        self.gates = put_rows("gdn_gates", gates, ttnn.float32)
        self.norm = loader.put(
            f"{key}.gdn_norm",
            lambda: get("norm.weight").float().reshape(1, 1, 1, -1),
            ttnn.float32,
        )
        # the norm of every head for prefill's `mix_norm`, as [1, heads, 1, DIM]
        self.head_norm = loader.put(
            f"{key}.gdn_head_norm",
            lambda: (
                get("norm.weight")
                .float()
                .reshape(1, 1, 1, -1)
                .expand(1, gdn.hv, 1, -1)
                .contiguous()
            ),
        )

    def plan(self, prefetcher: Prefetcher):
        """Add the prefetched weights to the plan, in the order of their use."""
        self.prefetcher = prefetcher
        self.in_item = self.ops.in_proj.prefetch(self.in_proj, prefetcher)
        self.out_item = self.ops.out_proj.prefetch(self.out_proj, prefetcher)

    def cache(self) -> GdnCache:
        return self.ops.gdn.cache()

    def decode(
        self, x: ttnn.Tensor, caches: list[GdnCache], meta: ttnn.Tensor
    ) -> ttnn.Tensor:
        """x: the mixed block input as `row_tiles` of the step's lanes, caches their states ->
        the block output as `row_tiles`, on both chips."""
        ops = self.ops
        proj = ops.in_proj(
            x, self.in_proj, fetch=fetched(self.prefetcher, self.in_item)
        )
        heads = ops.gdn(proj, self.core, caches, meta)
        proj.deallocate(True)
        out = ops.out_proj(
            heads, self.out_proj, fetch=fetched(self.prefetcher, self.out_item)
        )
        heads.deallocate(True)
        return out

    def prefill(
        self, x: ttnn.Tensor, cache: GdnCache, mask: ttnn.Tensor, tail: ttnn.Tensor
    ) -> ttnn.Tensor:
        """x: the mixed block input [1, 1, T, H] of the rows from the sequence's position; mask:
        [1, 1, T, 1], 1 on the active rows; tail [1, 1, 32, T]: row i < 3 picks the i-th of the last
        three active rows. The padding rows after them leave the state alone.

        Continues the cache's state, which must hold no step to fold (see `GdnCache`), leaves it
        with none, and returns the block output [1, 1, T, H] on both chips.
        """
        ops = self.ops
        gdn, pre = ops.gdn, ops.prefill
        T, C = x.shape[2], pre.channels
        w = pre.in_proj(self.in_proj)
        proj = ttnn.linear(x, w, compute_kernel_config=HIFI2)
        w.deallocate(True)

        def cols(t: ttnn.Tensor, first: int, end: int):
            return ttnn.slice(t, [0, 0, 0, first], [1, 1, T, end])

        z = cols(proj, gdn.z0 * TILE, (gdn.z0 + gdn.out_tiles) * TILE)
        ab = cols(proj, gdn.ab * TILE, (gdn.ab + 1) * TILE)
        # the causal conv over the history and the rows, then the history of the next pass
        hist = pre.read_hist(cache.hist)
        conv = causal_conv(proj, hist, self.taps, pre.shifts, C)
        hist.deallocate(True)
        last = ttnn.matmul(
            tail, proj, compute_kernel_config=HIFI3
        )  # one 1 per row: exact
        proj.deallocate(True)
        pre.write_hist(
            last, cache.hist
        )  # the history pages are the first tiles of a row
        last.deallocate(True)
        qk = gdn.kh * DIM
        q, k, v = (
            ttnn.reshape(cols(conv, a, b), [1, T, b - a])
            for a, b in ((0, qk), (qk, 2 * qk), (2 * qk, C))
        )
        conv.deallocate(True)
        dt = ttnn.slice(self.gates, [0, 0, 0, 0], [1, 1, 1, TILE])
        neg_a = ttnn.slice(self.gates, [0, 0, 1, 0], [1, 1, 2, TILE])
        ab = ttnn.typecast(ab, ttnn.float32)
        g = ttnn.multiply(ttnn.softplus(ttnn.add(ab, dt)), neg_a)
        g = ttnn.multiply(ttnn.maximum(g, -10.0), mask)  # the decode program's clamp
        beta = ttnn.multiply(ttnn.sigmoid(ab), mask)
        hv = gdn.hv
        g = ttnn.reshape(ttnn.slice(g, [0, 0, 0, 0], [1, 1, T, hv]), [1, T, hv])
        beta = ttnn.reshape(
            ttnn.slice(beta, [0, 0, 0, hv], [1, 1, T, 2 * hv]), [1, T, hv]
        )
        state = pre.read_state(cache.state)
        o, state2 = ttnn.transformer.chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            initial_state=state,
            output_final_state=True,
            chunk_size=32,
            num_key_heads=gdn.kh,
            scale=DIM**-0.5,
            output_head_major=True,
            **pre.chunk_consts,
        )
        state.deallocate(True)
        pre.write_state(state2, cache.state)
        state2.deallocate(True)
        # the gated RMS norm of every head: o is head-major [hv, T, DIM], which `mix_norm` reads
        # as streams and writes side by side as [1, 1, T, hv * DIM]
        o16 = ttnn.typecast(ttnn.reshape(o, [1, hv, T, DIM]), ttnn.bfloat16)
        o.deallocate(True)
        o, _ = mix_norm(o16, self.head_norm, pre.row_sum, gdn.eps, ch=DIM // TILE)
        o16.deallocate(True)
        # Qwen4's output gate is a sigmoid (`output_gate_type`)
        heads = ttnn.multiply(o, ttnn.sigmoid(z))
        o.deallocate(True)
        w = pre.out_proj(self.out_proj)
        out = ttnn.linear(heads, w, compute_kernel_config=HIFI2)
        w.deallocate(True)
        out = cols(out, 0, pre.out_cols)
        return pair_reduce(ops.place, out)

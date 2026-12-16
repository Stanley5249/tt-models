"""Inkling 2 Mini on an N300, as TTNN ops around two programs of its own.

Prefill and decode run the same code. A pass is a tile tensor of rows, and a `Pass` says which
position of which sequence every row holds. A prefill pass holds consecutive positions of one sequence.
A decode step holds up to `step_rows` consecutive positions of every lane, lane b from row b * step_rows on, so it can
verify drafts. A lane is where a running sequence keeps its state.

Each chip holds half of the attention heads and half of every expert, and the chips add their halves.

Nothing needs a repair when a step wrote positions that are then rejected: the keys, the values and the inputs
of the convolutions are stored by position, and the next step overwrites them.

Names follow `reference.py`, which explains the architecture.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import ttnn

from tt_models.common.device import (
    HIFI3,
    TILE,
    WeightLoader,
    matmul_config,
    norm_weight,
)
from tt_models.common.ops.feed_forward import FeedForwardOp, down_blocks, gate_up_units
from tt_models.common.ops.lm_head import LmHead
from tt_models.common.ops.norm import gamma_tile_row, rms_norm
from tt_models.common.ops.pair_reduce import pair_reduce
from tt_models.common.ops.placement import Placement
from tt_models.common.ops.routed_experts import routed_experts
from tt_models.common.ops.router import route, route_rows
from tt_models.common.timeline import scope
from tt_models.models.inkling2.cache import KvPool
from tt_models.models.inkling2.checkpoint import Checkpoint
from tt_models.models.inkling2.config import Visit
from tt_models.models.inkling2.ops.attend import (
    KV,
    STEP_ROWS,
    Cache,
    attend,
    distance_table,
    store,
)
from tt_models.models.inkling2.ops.convolve import TAPS, convolve, state_shape
from tt_models.models.inkling2.ops.parts import (
    Span,
    parts_page,
    prefill_parts,
    step_parts,
)
from tt_models.models.inkling2.ops.read import Message, Read, read
from tt_models.models.inkling2.ops.rows import from_rows, to_rows

PASS_ROWS = 256  # most rows of a prefill pass
MAX_STEP = 16  # most rows of a decode step: `read` keeps its numbers in one tile face
EPSILON = 1e-6
FEATURES = (5, 23, 41)  # visits before which the drafter reads the residual stream
GATES = (
    "attn",
    "k",
    "v",
    "mlp",
)  # what a loop message changes, in the order of its queries
GRID = 64  # cores
WIDE = 32  # output tiles that are worth all cores
BLOCK_TILES = 128  # most weight tiles of a matmul block on a core
BF16, F32, RM = ttnn.bfloat16, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


@dataclass
class Pass:
    """The device inputs of a pass, besides its embeddings."""

    parts: ttnn.Tensor  # the records of kernels/rows.hpp
    tau: ttnn.Tensor  # [1, 1, T, 1]: the score scale of the global layers
    rows: int
    step_rows: int | None  # rows per lane of a decode step
    positions: ttnn.Tensor | None = (
        None  # int32 [1, 1, 1, 32] of a step, -1 for idle rows
    )

    @property
    def memory(self) -> ttnn.MemoryConfig:
        """Where the residual stream lies."""
        return DRAM if self.step_rows is None else ttnn.L1_MEMORY_CONFIG


class Norm:
    """Scale rows to a mean square of one, and then by a weight."""

    def __init__(
        self,
        put: Callable[..., ttnn.Tensor],
        name: str,
        weight: Callable[[], torch.Tensor],
    ) -> None:
        """Upload the weight [C] in the layout of each program."""
        self.sticks = put(name, lambda: norm_weight(weight()), layout=RM)
        self.tiles = put(f"{name}_tiles", lambda: gamma_tile_row(weight()))

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Normalize [1, 1, T, C]."""
        if x.shape[2] == TILE:
            # TTNN's program would run on one core.
            return rms_norm(x, self.tiles, EPSILON)
        return rms(x, self.sticks)


def rms(x: ttnn.Tensor, weight: ttnn.Tensor | None = None) -> ttnn.Tensor:
    """`Norm` for any shape."""
    return ttnn.rms_norm(
        x,
        weight=weight,
        epsilon=EPSILON,
        memory_config=DRAM,
        compute_kernel_config=HIFI3,
    )


@dataclass
class Stream:
    """The residual stream, see `reference.Stream`. Finished blocks are kept normalized."""

    partial: ttnn.Tensor
    unit: Norm  # without a weight
    blocks: list[ttnn.Tensor] = field(default_factory=list)

    def sources(self) -> list[ttnn.Tensor]:
        """What a sublayer reads, normalized."""
        return [*self.blocks, self.unit(self.partial)]


def linear(
    x: ttnn.Tensor,
    w: ttnn.Tensor,
    dtype: ttnn.DataType = BF16,
    activation: str | None = None,
) -> ttnn.Tensor:
    """x @ w for few or many rows."""
    inner, cols = w.shape[2] // TILE, w.shape[3] // TILE
    if x.shape[2] == TILE and cols >= WIDE:
        # The 2D program gives a single row to 8 cores. This one splits the columns over all of them.
        per = -(-cols // GRID)
        config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(8, 8),
            in0_block_w=math.gcd(inner, 8),
            out_subblock_h=1,
            out_subblock_w=next(s for s in (4, 3, 2, 1) if per % s == 0),
            per_core_M=1,
            per_core_N=per,
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=True,
        )
    else:
        config = matmul_config(x, w)
        # The widest projections would not fit in L1 with the usual block.
        config.in0_block_w = next(
            b
            for b in range(config.in0_block_w, 0, -1)
            if inner % b == 0 and b * config.per_core_N <= BLOCK_TILES
        )
    return ttnn.linear(
        x,
        w,
        program_config=config,
        compute_kernel_config=HIFI3,
        memory_config=DRAM,
        dtype=dtype,
        activation=activation,
    )


def clip(x: ttnn.Tensor, threshold: float, scale: float = 1.0) -> ttnn.Tensor:
    """Shrink rows longer than the threshold, and scale all rows."""
    square = ttnn.sum(ttnn.square(x), -1, keepdim=True, compute_kernel_config=HIFI3)
    factor = ttnn.multiply(ttnn.rsqrt(ttnn.add(square, 1e-6)), threshold * scale)
    return ttnn.multiply(x, ttnn.minimum(factor, scale))


def weighted(
    values: ttnn.Tensor, weights: ttnn.Tensor, memory: ttnn.MemoryConfig = DRAM
) -> ttnn.Tensor:
    """Sum of values [1, N, T, C] times weights that broadcast to them, over N."""
    return ttnn.sum(
        ttnn.multiply(values, weights),
        1,
        keepdim=True,
        compute_kernel_config=HIFI3,
        memory_config=memory,
    )


def columns(x: ttnn.Tensor, start: int, end: int) -> ttnn.Tensor:
    """x[..., start:end]."""
    s = x.shape
    return ttnn.slice(x, [0, 0, 0, start], [s[0], s[1], s[2], end], memory_config=DRAM)


def mix(sources: list[ttnn.Tensor], queries: ttnn.Tensor) -> list[ttnn.Tensor]:
    """Read normalized sources with each query. queries [1, 1, H, 32 Q]: query q in column 32 q."""
    count = queries.shape[3] // TILE
    if len(sources) == 1:
        return sources * count
    values = ttnn.concat(sources, 1, memory_config=DRAM)
    scores = ttnn.matmul(
        values, queries, compute_kernel_config=HIFI3, memory_config=DRAM, dtype=BF16
    )
    weights = ttnn.softmax(scores, 1, compute_kernel_config=HIFI3)
    return [
        weighted(values, columns(weights, q * TILE, q * TILE + 1)) for q in range(count)
    ]


class Layer:
    """The weights of a layer."""

    def __init__(
        self, i: int, ckpt: Checkpoint, load: WeightLoader, op: FeedForwardOp, tp: int
    ) -> None:
        """Upload the weights, or read them from the cache."""
        self.index = i
        self.cfg = cfg = ckpt.config
        self.local = cfg.is_local(i)
        self.op = op
        p = f"layers.{i}."
        hidden, heads = cfg.hidden_size, cfg.num_attention_heads

        def get(name: str) -> torch.Tensor:
            return ckpt.get(name).float()

        def put(
            name: str,
            build: Callable[[], torch.Tensor],
            dtype: ttnn.DataType = BF16,
            **kwargs: Any,
        ) -> ttnn.Tensor:
            return load.put(f"L{i}.{name}", build, dtype, **kwargs)

        def queries(name: str) -> torch.Tensor:
            return query_columns(get(name).view(-1, hidden) * hidden**-0.5)

        self.attn_queries = (
            put("attn_queries", lambda: queries(f"attn_res.attn_queries.{i - 1}"))
            if i
            else None
        )
        self.mlp_query = put("mlp_query", lambda: queries(f"attn_res.mlp_queries.{i}"))
        names = ["attn_norm"] if self.local else [f"{s}_input_norm" for s in "qkv"]
        self.attn_norms = [
            Norm(put, n, lambda n=n: get(f"{p}{n}.weight")) for n in names
        ] * (3 if self.local else 1)
        self.mlp_norm = Norm(put, "mlp_norm", lambda: get(p + "mlp_norm.weight"))

        def by_chip(*parts: torch.Tensor) -> torch.Tensor:
            """Columns for `shard_dim` 3: every chip's share of each part side by side."""
            shares = zip(*(part.chunk(tp, -1) for part in parts), strict=True)
            return torch.cat([x for share in shares for x in share], -1)

        # One projection gives the queries, the gates, r and the sinks of a chip's heads. Each head's
        # r and sink fill a tile column of their own.
        def from_q() -> torch.Tensor:
            a = p + "attn."
            q = get(a + "wq_du.weight") * get(a + "q_l2_clip.scale").view(-1, 1)
            r = get(a + "wr_du.weight") * get(a + "rel_l2_clip.scale").view(-1, 1)
            r = r.view(heads, cfg.d_rel, hidden)
            sink = get(a + "attn_sink_proj.weight")[:, None]
            r, sink = (
                torch.nn.functional.pad(t, (0, 0, 0, TILE - t.shape[1])).flatten(0, 1)
                for t in (r, sink)
            )
            parts = (q, get(a + "gate_attn.weight"), r, sink)
            return by_chip(*(part.T for part in parts))[None, None]

        self.w_q = put("w_q_split", from_q, KV, shard_dim=3)
        self.w_k, self.w_v = (
            put(
                f"w_{s}_split",
                lambda s=s: get(f"{p}attn.w{s}_dv.weight").T[None, None],
                KV,
                shard_dim=3,
            )
            for s in "kv"
        )
        self.w_o = put(
            "w_o_split",
            lambda: get(p + "attn.wo_ud.weight").T[None, None],
            KV,
            shard_dim=2,
        )
        self.table = put(
            "distance_table_steps",
            lambda: distance_table(
                get(p + "attn.rel_logits_proj.proj"), local=self.local
            )[None, None],
            KV,
        )

        def static(name: str) -> torch.Tensor:
            # the checkpoint has the oldest token first
            return taps(get(name).squeeze(1).flip(1).T, TAPS + 1)

        terms = 2 * TAPS + 1  # of a convolution whose taps change with the token

        def kv_taps() -> torch.Tensor:
            if self.local:
                return by_chip(*(static(f"{p}attn.{s}_sconv.weight") for s in "kv"))
            names = [f"{p}attn.{s}_sconv.static_w" for s in "kv"]
            return by_chip(*(taps(get(name), terms) for name in names))

        def change(stream: str) -> torch.Tensor:
            # A chip's output has 4 columns per head, the keys' heads first. Either stream fills its half.
            w = get(f"{p}attn.{stream}_sconv.weight_proj").T * terms**-0.5
            empty = torch.zeros_like(w)
            return by_chip(*((w, empty) if stream == "k" else (empty, w)))[None, None]

        self.kv_taps = put("kv_taps_split", kv_taps, shard_dim=3)
        self.w_change = (
            None
            if self.local
            else [
                put(f"w_change_{s}_split", lambda s=s: change(s), shard_dim=3)
                for s in "kv"
            ]
        )
        self.attn_taps = put("attn_taps", lambda: static(p + "attn_sconv.weight"))
        self.mlp_taps = put("mlp_taps", lambda: static(p + "mlp_sconv.weight"))

        self.messages: ttnn.Tensor | None = None
        self.controllers: dict[str, tuple[ttnn.Tensor, ttnn.Tensor]] = {}
        if i in cfg.core:

            def message_queries() -> torch.Tensor:
                own = get("middle_cycle_cross_pass_queries").view(-1, 2, hidden)
                kv = get("middle_cycle_cross_pass_kv_queries").view(-1, 2, hidden)
                at = i - cfg.core_start
                rows = [own[at, 0], kv[at, 0], kv[at, 1], own[at, 1]]
                return query_columns(torch.stack(rows) * hidden**-0.5)

            self.messages = put("message_queries", message_queries)
            self.controllers = {
                s: (
                    put(
                        f"down_{s}",
                        lambda c=c: get(c + "down_weight").T[None, None],
                    ),
                    put(
                        f"up_{s}_signed",
                        lambda c=c: torch.cat(
                            [-get(c + "forget_weight").T, get(c + "gain_weight").T], -1
                        )[None, None],
                    ),
                )
                for s in GATES
                for c in [f"{p}controllers.{s}."]
            }

        # The router. Its logits rank the experts after a sigmoid and a bias.
        self.router = put("router", lambda: get(p + "mlp.gate.weight").T[None, None])
        self.router_bias = put(
            "router_bias", lambda: get(p + "mlp.gate.bias").view(1, 1, 1, -1), F32
        )

        def gate_up() -> torch.Tensor:
            w = ckpt.experts(i, "w13")
            gate = w[:, 0::2] / cfg.mlp_gate_softcap
            return gate_up_units(
                torch.cat([gate, w[:, 1::2] / cfg.mlp_up_softcap], 1), load.tp
            )

        def down() -> torch.Tensor:
            cap = cfg.mlp_gate_softcap * cfg.mlp_up_softcap
            return down_blocks(ckpt.experts(i, "w2") * cap, load.tp, op.stride)

        self.gate_up, self.down = (
            put(
                name,
                build,
                op.dtype,
                shard_dim=0,
                memory_config=op.place.shard_memory_config(tiles),
            )
            for name, build, tiles in (
                ("gate_up", gate_up, op.gu_tiles),
                ("down", down, op.d_tiles),
            )
        )


def query_columns(queries: torch.Tensor) -> torch.Tensor:
    """[Q, H] -> [1, 1, H, 32 Q], for `mix`."""
    out = torch.zeros(queries.shape[1], queries.shape[0] * TILE)
    out[:, ::TILE] = queries.T
    return out[None, None]


def taps(w: torch.Tensor, terms: int) -> torch.Tensor:
    """[4, C] by lag -> the factors [1, 4, 1, C] of a convolution with a residual path."""
    w = w.clone()
    w[0] += 1
    return (w * terms**-0.5).view(1, TAPS, 1, -1)


class VisitState:
    """The latest inputs of a visit's convolutions (kernels/convolve.hpp)."""

    def __init__(
        self, layer: Layer, mesh: ttnn.MeshDevice, lanes: int, snapshots: int
    ) -> None:
        """Reserve it for the lanes and the snapshots."""
        cfg = layer.cfg

        def state(channels: int) -> ttnn.Tensor:
            shape = state_shape(lanes, snapshots, channels)
            return ttnn.zeros(shape, BF16, ttnn.TILE_LAYOUT, mesh, DRAM)

        heads = 2 * cfg.num_key_value_heads // mesh.get_num_devices()
        self.kv = state(heads * cfg.head_dim)
        self.attn = state(cfg.hidden_size)
        self.mlp = state(cfg.hidden_size)


class Inkling2:
    """The text model with a fixed number of lanes."""

    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        ckpt: Checkpoint,
        cache_root: Path = Path("cache"),
        lanes: int = 4,
        max_tokens: int = 8192,
        snapshots: int = 0,
    ) -> None:
        """Load the weights and reserve the state of the convolutions. `reserve` adds the KV cache."""
        self.mesh, self.lanes, self.snapshots = mesh, lanes, snapshots
        self.max_tokens = max_tokens
        self.pool: KvPool | None = None
        self.cfg = cfg = ckpt.config
        self.place = place = Placement(mesh)
        tp = mesh.get_num_devices()
        load = WeightLoader(mesh, cache_root / f"{ckpt.cache_name}-tp{tp}-bfp4")
        self.op = FeedForwardOp(
            place,
            cfg.hidden_size,
            cfg.intermediate_size // tp,
            cfg.n_routed_experts,
            ttnn.bfloat4_b,
            ttnn.MathFidelity.LoFi,
            gate_cap=cfg.mlp_gate_softcap,
        )
        self.visits = cfg.visits
        self.layers = {
            i: Layer(i, ckpt, load, self.op, tp)
            for i in sorted({v.layer for v in self.visits})
        }
        self.states = [
            VisitState(self.layers[v.layer], mesh, lanes, snapshots)
            for v in self.visits
        ]
        # What the drafter reads of a pass, when a list is set: the residual stream before some visits.
        self.features: list[ttnn.Tensor] | None = None
        self.ones = self.put(torch.ones(1, 1, TILE, TILE), KV)
        self.route_scale = self.put(
            torch.full((1, 1, 1, cfg.n_routed_experts), cfg.route_scale), layout=RM
        )
        self.output_query = load.put(
            "output_query",
            lambda: query_columns(
                ckpt.get("attn_res.output_query").float().view(1, -1)
                * cfg.hidden_size**-0.5
            ),
        )
        self.norm = Norm(load.put, "norm", lambda: ckpt.get("norm.weight"))
        self.unit = Norm(load.put, "unit", lambda: torch.ones(cfg.hidden_size))
        self.embed_weight = ckpt.get("embed.weight")
        self.embed_norm = ckpt.get("embed_norm.weight").float()
        self.lm_head = LmHead(
            place, cfg.hidden_size, cfg.vocab_size // tp, ttnn.bfloat8_b
        )

        def unembed() -> list[torch.Tensor]:
            w = ckpt.get("unembed.weight").float()
            w[cfg.unpadded_vocab_size :] = 0
            return list(w.T.chunk(tp, dim=-1))

        self.unembed = self.lm_head.upload(load, "unembed", unembed)

    def put(
        self,
        x: torch.Tensor,
        dtype: ttnn.DataType = BF16,
        layout: ttnn.Layout = ttnn.TILE_LAYOUT,
        *,
        host: bool = False,
    ) -> ttnn.Tensor:
        """Copy a tensor to both chips, or prepare that copy on the host."""
        return ttnn.from_torch(
            x,
            dtype=dtype,
            layout=layout,
            device=None if host else self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=None if host else DRAM,
        )

    def reserve(self, blocks: int) -> KvPool:
        """Allocate the KV cache."""
        self.pool = KvPool(self.mesh, self.cfg, self.lanes, self.max_tokens, blocks)
        return self.pool

    def reserve_all(self) -> None:
        """Allocate a KV cache that holds `max_tokens` positions of every lane, without vLLM."""
        window = self.cfg.sliding_window_size + PASS_ROWS
        blocks = KvPool.needed(self.cfg, self.lanes, self.max_tokens, window)
        self.reserve(blocks).assign(self.max_tokens, window)

    def logits(self, hidden: ttnn.Tensor, row: int, count: int = 1) -> torch.Tensor:
        """Soft-capped logits [count, V] of the real vocabulary for rows of a pass that share a tile."""
        tile = row // TILE * TILE
        rows = ttnn.slice(
            hidden,
            [0, 0, tile, 0],
            [1, 1, tile + TILE, hidden.shape[3]],
            memory_config=DRAM,
        )
        out = self.lm_head.allocate_logits(TILE)
        self.lm_head(rows, self.unembed, out)
        host = ttnn.to_torch(
            out, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1)
        )
        cap = self.cfg.final_logit_softcapping
        first = row - tile
        logits = host.float()[
            0, 0, first : first + count, : self.cfg.unpadded_vocab_size
        ]
        return torch.tanh(logits / cap) * cap

    # -- passes ------------------------------------------------------------------

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Normalized embeddings [1, 1, T, H]."""
        x = self.embed_weight[ids].float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        return (x * self.embed_norm)[None, None]

    def tau(self, positions: torch.Tensor) -> torch.Tensor:
        """[1, 1, T, 1]: the score scale of the global layers, which grows with the context."""
        past = (positions + 1) / self.cfg.log_scaling_n_floor
        return (1 + self.cfg.log_scaling_alpha * past.clamp(min=1).log()).view(
            1, 1, -1, 1
        )

    def prefill(
        self,
        lane: int,
        ids: torch.Tensor,
        start: int = 0,
        resume: int = -1,
        save: int = -1,
        save_at: int = 0,
    ) -> ttnn.Tensor:
        """Compute positions [start, start + len(ids)) of a sequence whose state ends at `start`.

        At most a pass. resume: continue from this snapshot and not from what the lane holds. save: the
        snapshot to take at position `save_at` of the pass. Returns the output [1, 1, T, H], whose row 0 is
        position start // 32 * 32.
        """
        base, end = start // TILE * TILE, start + len(ids)
        rows = -(-(end - base) // TILE) * TILE
        if rows > PASS_ROWS or end > self.max_tokens:
            raise ValueError(f"positions [{start}, {end}) do not fit a pass")
        span = Span(lane, start, len(ids), start - base, resume, save, save_at)
        padded = torch.zeros(rows, dtype=torch.long)
        padded[start - base : end - base] = ids
        at = Pass(
            self.put(parts_page(prefill_parts(span)), ttnn.uint32, RM),
            self.put(self.tau(torch.arange(base, base + rows))),
            rows,
            None,
        )
        return self.forward(self.put(self.embed(padded)), at)

    def forward(self, x: ttnn.Tensor, at: Pass) -> ttnn.Tensor:
        """Run every visit and return the normalized output."""
        cfg = self.cfg
        stream = Stream(x, self.unit)
        prelude, bank = stream, None
        assert self.pool is not None, "reserve the KV cache first"
        for visit, state, cache in zip(
            self.visits, self.states, self.pool.visits, strict=True
        ):
            if visit.layer == cfg.core_start:
                if visit.loop == 0:
                    prelude = Stream(stream.partial, self.unit, list(stream.blocks))
                else:
                    bank = stream.sources()[len(prelude.blocks) + 1 :]
                    stream = Stream(prelude.partial, self.unit, list(prelude.blocks))
            if visit.layer == cfg.core_end:
                bank = None
            if self.features is not None and visit.number in FEATURES:
                self.features.append(ttnn.clone(stream.partial))
            with scope(f"visit {visit.number}"):
                self._visit(visit, state, cache, stream, bank, at)
        with scope("output"):
            return self.norm(mix(stream.sources(), self.output_query)[0])

    def _visit(
        self,
        visit: Visit,
        state: VisitState,
        cache: Cache,
        stream: Stream,
        bank: list[ttnn.Tensor] | None,
        at: Pass,
    ) -> None:
        cfg, layer = self.cfg, self.layers[visit.layer]
        messages = None
        if bank is not None and at.step_rows is None:
            messages = mix(bank, layer.messages)
        with scope("read"):
            if layer.attn_queries is None:
                inputs = [layer.attn_norms[0](stream.partial)] * 3
            elif at.step_rows is not None:
                inputs = self._read(layer, stream, bank, self.live(at))
            else:
                reads = mix(stream.sources(), layer.attn_queries)
                reads = reads * (3 // len(reads))
                if messages is not None:
                    reads = [
                        self._blend(layer, s, x, message)
                        for s, x, message in zip(GATES, reads, messages, strict=False)
                    ]
                inputs = [
                    norm(x) for x, norm in zip(reads, layer.attn_norms, strict=True)
                ]
        with scope("attention"):
            out = self.attention(layer, state, cache, inputs, at)
            attended = self.convolve(out, state.attn, layer.attn_taps, at)
        if visit.layer % cfg.n_layers_per_attn_res_block == 0:
            stream.blocks.append(self.unit(stream.partial))
            stream.partial = attended
        else:
            stream.partial = ttnn.add(stream.partial, attended, memory_config=at.memory)
        with scope("read"):
            if at.step_rows is not None:
                x = self._read(layer, stream, bank, self.live(at), mlp=True)[0]
            else:
                x = mix(stream.sources(), layer.mlp_query)[0]
                if messages is not None:
                    x = self._blend(layer, "mlp", x, messages[3])
                x = layer.mlp_norm(x)
        with scope("experts"):
            out = self.experts(layer, x, at)
            out = self.convolve(out, state.mlp, layer.mlp_taps, at)
        stream.partial = ttnn.add(stream.partial, out, memory_config=at.memory)

    def live(self, at: Pass) -> int:
        """Rows of a decode step."""
        return self.lanes * (at.step_rows or 0)

    def convolve(
        self,
        x: ttnn.Tensor,
        state: ttnn.Tensor,
        taps: ttnn.Tensor,
        at: Pass,
        change: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """`convolve` with the lanes of the model."""
        return convolve(x, state, taps, at.parts, self.lanes, change, at.memory)

    def _read(
        self,
        layer: Layer,
        stream: Stream,
        bank: list[ttnn.Tensor] | None,
        rows: int,
        *,
        mlp: bool = False,
    ) -> list[ttnn.Tensor]:
        """The inputs q, k and v of the attention, or the one of the experts, in a decode step."""
        queries = layer.mlp_query if mlp else layer.attn_queries
        assert queries is not None, "the first layer reads no earlier output"
        norms = [layer.mlp_norm] if mlp else layer.attn_norms
        gates = GATES[3:] if mlp else GATES[:3]
        # Without messages, a local layer reads the same input three times.
        own = len(gates) if bank else queries.shape[3] // TILE
        reads = [
            Read(
                min(i, queries.shape[3] // TILE - 1),
                norm.tiles,
                Message(
                    layer.messages,
                    GATES.index(gate),
                    *layer.controllers[gate],
                )
                if bank
                else None,
            )
            for i, (norm, gate) in enumerate(zip(norms, gates, strict=True))
        ][:own]
        out = read([*stream.blocks, stream.partial], bank, queries, reads, rows)
        return out * (len(gates) // own)

    def _blend(
        self, layer: Layer, name: str, dest: ttnn.Tensor, message: ttnn.Tensor
    ) -> ttnn.Tensor:
        """Blend a loop message into a sublayer input."""
        down, up = layer.controllers[name]
        both = ttnn.concat(
            [self.unit(dest), self.unit(message)], -1, memory_config=DRAM
        )
        change = ttnn.tanh(linear(linear(both, down), up))
        hidden = self.cfg.hidden_size
        forget, gain = columns(change, 0, hidden), columns(change, hidden, 2 * hidden)
        kept = ttnn.add(dest, ttnn.multiply(forget, dest))
        return ttnn.add(kept, ttnn.multiply(gain, message))

    def attention(
        self,
        layer: Layer,
        state: VisitState,
        cache: Cache,
        inputs: list[ttnn.Tensor],
        at: Pass,
    ) -> ttnn.Tensor:
        """Attend with the normalized q, k and v inputs. Stores the keys and values."""
        cfg, tp = self.cfg, self.mesh.get_num_devices()
        assert self.pool is not None
        pages, lanes = self.pool.tables, self.lanes
        heads, kv_heads, dim = (
            cfg.num_attention_heads // tp,
            cfg.num_key_value_heads // tp,
            cfg.head_dim,
        )
        xq, xk, xv = inputs
        flat = linear(xq, layer.w_q)
        wide = heads * dim
        q, gate = columns(flat, 0, wide), columns(flat, wide, 2 * wide)
        # r and the sinks, as heads of one tile column
        small = split_heads(columns(flat, 2 * wide, flat.shape[3]), 2 * heads)
        r = ttnn.slice(small, [0, 0, 0, 0], [1, heads, at.rows, TILE])
        sink = ttnn.slice(small, [0, heads, 0, 0], [1, 2 * heads, at.rows, TILE])
        q = clip(split_heads(q, heads), cfg.qk_l2_clip_threshold, 1 / math.sqrt(dim))
        r = clip(r, cfg.rel_l2_clip_threshold)
        if not layer.local:
            q, r = ttnn.multiply(q, at.tau), ttnn.multiply(r, at.tau)

        kv = [linear(xk, layer.w_k), linear(xv, layer.w_v)]
        change = None
        if layer.w_change is not None:
            change = ttnn.add(
                *(linear(x, w) for x, w in zip((xk, xv), layer.w_change, strict=True))
            )
        kv = self.convolve(
            ttnn.concat(kv, -1, memory_config=DRAM),
            state.kv,
            layer.kv_taps,
            at,
            change,
        )
        kv = split_heads(kv, 2 * kv_heads)
        k = ttnn.slice(kv, [0, 0, 0, 0], [1, kv_heads, at.rows, dim])
        v = ttnn.slice(kv, [0, kv_heads, 0, 0], [1, 2 * kv_heads, at.rows, dim])
        k, v = clip(k, cfg.qk_l2_clip_threshold), rms(v)
        store(cache, ttnn.typecast(k, KV), ttnn.typecast(v, KV), at.parts, pages, lanes)
        out = attend(
            q,
            r,
            sink,
            cache,
            layer.table,
            self.ones,
            at.parts,
            pages,
            lanes,
            at.step_rows,
        )
        out = ttnn.experimental.nlp_concat_heads(out, memory_config=DRAM)
        out = linear(ttnn.multiply(out, ttnn.sigmoid(gate)), layer.w_o)
        return pair_reduce(self.place, out)

    def experts(self, layer: Layer, x: ttnn.Tensor, at: Pass) -> ttnn.Tensor:
        """Sum each row's experts."""
        cfg = self.cfg
        logits = linear(x, layer.router, F32)
        keys = ttnn.add(ttnn.sigmoid(logits), layer.router_bias)
        both = ttnn.concat([keys, ttnn.log_sigmoid(logits)], -1, memory_config=DRAM)
        experts, top_k = cfg.n_routed_experts, cfg.num_experts_per_tok
        kwargs = {"ranked": experts, "values_at": experts}
        if at.positions is None:
            routes = route(both, self.route_scale, top_k, **kwargs)
            out = routed_experts(self.op, x, routes, layer.gate_up, layer.down, top_k)
            return pair_reduce(self.place, out)
        live = self.live(at)
        dense = route_rows(both, self.route_scale, at.positions, live, top_k, **kwargs)
        rows = to_rows(self.place, x, live)
        out = self.op(rows, dense, layer.gate_up, layer.down)
        return from_rows(self.place, out)


def split_heads(x: ttnn.Tensor, heads: int) -> ttnn.Tensor:
    """[1, 1, T, heads * D] -> [1, heads, T, D] for a D of whole tiles."""
    return ttnn.experimental.nlp_create_qkv_heads(
        x, num_heads=heads, num_kv_heads=0, transpose_k_heads=False, memory_config=DRAM
    )[0]


class Decoder:
    """The traced decode step of all lanes, with up to `step_rows` positions of each."""

    def __init__(self, model: Inkling2, step_rows: int = 1) -> None:
        """Allocate the inputs. Every lane starts idle."""
        self.model, self.step_rows = model, step_rows
        self.rows = model.lanes * step_rows
        if self.rows > MAX_STEP or step_rows > STEP_ROWS:
            raise ValueError(f"{model.lanes} lanes of {step_rows} rows")
        self.inputs = {
            name: model.put(value, dtype, layout)
            for name, (value, dtype, layout) in self._host({}, {}).items()
        }
        i = self.inputs
        self.at = Pass(i["parts"], i["tau"], TILE, step_rows, i["positions"])
        self.trace: int | None = None
        self.best: ttnn.Tensor | None = None

    def _host(
        self, tokens: dict[int, list[int]], spans: dict[int, Span]
    ) -> dict[str, tuple[torch.Tensor, ttnn.DataType, ttnn.Layout]]:
        """The inputs of a step."""
        ids = torch.zeros(TILE, dtype=torch.long)
        positions = torch.full([TILE], -1, dtype=torch.int32)
        for lane, span in spans.items():
            rows = slice(span.row, span.row + span.count)
            ids[rows] = torch.tensor(tokens[lane])
            positions[rows] = torch.arange(
                span.start, span.start + span.count, dtype=torch.int32
            )
        parts = step_parts(
            [
                spans.get(lane, Span(lane, 0, 0, lane * self.step_rows))
                for lane in range(self.model.lanes)
            ]
        )
        tile = ttnn.TILE_LAYOUT
        return {
            "x": (self.model.embed(ids), BF16, tile),
            "tau": (self.model.tau(positions.clamp(min=0)), BF16, tile),
            "positions": (positions.view(1, 1, 1, -1), ttnn.int32, RM),
            "parts": (parts_page(parts), ttnn.uint32, RM),
        }

    def _graph(self) -> ttnn.Tensor:
        hidden = self.model.forward(self.inputs["x"], self.at)
        with scope("head"):
            rows = to_rows(self.model.place, hidden, self.rows)
            return self.model.lm_head(rows, self.model.unembed)

    def capture(self) -> None:
        """Compile the step, then record it. Every lane must be idle."""
        self._graph()
        mesh = self.model.mesh
        self.trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        self.best = self._graph()
        ttnn.end_trace_capture(mesh, self.trace, cq_id=0)

    def step(
        self,
        tokens: dict[int, list[int]],
        starts: dict[int, int],
        snapshots: dict[int, tuple[int, int, int]] | None = None,
    ) -> dict[int, list[int]]:
        """Feed every lane its tokens from its start on. Returns the best token after each of them.

        snapshots: (resume, save, save_at) of a lane, see `Inkling2.prefill`.
        """
        extra = snapshots or {}
        spans = {
            lane: Span(
                lane,
                starts[lane],
                len(ids),
                lane * self.step_rows,
                *extra.get(lane, ()),
            )
            for lane, ids in tokens.items()
        }
        for name, (value, dtype, layout) in self._host(tokens, spans).items():
            host = self.model.put(value, dtype, layout, host=True)
            ttnn.copy_host_to_device_tensor(host, self.inputs[name])
        if self.trace is None:
            self.best = self._graph()
        else:
            ttnn.execute_trace(self.model.mesh, self.trace, cq_id=0, blocking=False)
        assert self.best is not None
        # every chip's best (logit bits, token) of each row
        pairs = torch.stack(
            [
                ttnn.to_torch(t).to(torch.int64).view(-1, 2)[: self.rows]
                for t in ttnn.get_device_tensors(self.best)
            ]
        )
        values = pairs[..., 0].to(torch.int32).view(torch.float32)
        best = pairs[values.argmax(0), torch.arange(self.rows), 1].tolist()
        return {lane: best[s.row : s.row + s.count] for lane, s in spans.items()}

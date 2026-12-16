"""Inkling 2 Mini on an N300, as TTNN ops around two programs of its own.

Prefill and decode run the same code. A pass is a tile tensor of rows, and a `Pass` says which
position of which sequence every row holds. A prefill pass holds consecutive positions of one sequence.
A decode step holds up to `step_rows` consecutive positions of several lanes, so it can verify drafts (`steps.py`).
A lane is where a running sequence keeps its state.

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

from tt_models.common.device import HIFI3, TILE, WeightLoader
from tt_models.common.ops.dram_linear import DramLinear
from tt_models.common.ops.feed_forward import FeedForwardOp, down_blocks, gate_up_units
from tt_models.common.ops.head import Head
from tt_models.common.ops.pair_reduce import pair_reduce
from tt_models.common.ops.placement import Placement
from tt_models.common.ops.program import tile_rows
from tt_models.common.ops.routed_experts import routed_experts
from tt_models.common.ops.router import PARTS, DecodeRouter, route, router_shards
from tt_models.common.timeline import scope
from tt_models.models.inkling2.cache import KvPool
from tt_models.models.inkling2.checkpoint import Checkpoint
from tt_models.models.inkling2.config import Config, Visit
from tt_models.models.inkling2.draft import Angles, Drafter
from tt_models.models.inkling2.ops.attend import (
    KV,
    Cache,
    Columns,
    attend,
    attend_rows,
    distance_table,
    store,
)
from tt_models.models.inkling2.ops.convolve import (
    TAPS,
    advance,
    convolve,
    state_shape,
)
from tt_models.models.inkling2.ops.heads import Limits, prepare_heads
from tt_models.models.inkling2.ops.parts import Span, parts_page, prefill_parts
from tt_models.models.inkling2.ops.read import Message, Read, read
from tt_models.models.inkling2.ops.rows import from_rows
from tt_models.models.inkling2.tensors import (
    BF16,
    DRAM,
    F32,
    RM,
    Norm,
    clip,
    columns,
    linear,
    rms,
    split_heads,
    weighted,
)

PASS_ROWS = 256  # most rows of a prefill pass
KEPT_LOGITS = 16  # candidates per row and worker of the head
IN_COLS, OUT_COLS = 7, 3  # width tiles per block of the projections in a step
FEATURES = (5, 23, 41)  # visits before which the drafter reads the residual stream
GATES = (
    "attn",
    "k",
    "v",
    "mlp",
)  # what a loop message changes, in the order of its queries


@dataclass
class Pass:
    """The device inputs of a pass, besides its embeddings."""

    parts: ttnn.Tensor  # the records of kernels/rows.hpp
    # the score scale of the global layers: [1, 1, T, 1], or a float32 page [1, 1, 1, 32] in a step
    tau: ttnn.Tensor
    rows: int
    angles: Angles | None  # for the drafter
    step_rows: int | None = None  # rows per lane of a decode step
    positions: ttnn.Tensor | None = None  # int32 [1, 1, 1, 32] of a step, -1 for idle


@dataclass
class Stream:
    """The residual stream, see `reference.Stream`. Finished blocks are kept normalized."""

    partial: ttnn.Tensor
    unit: Callable[[ttnn.Tensor], ttnn.Tensor]  # the norm without a weight
    blocks: list[ttnn.Tensor] = field(default_factory=list)

    def sources(self) -> list[ttnn.Tensor]:
        """What a sublayer reads, normalized."""
        return [*self.blocks, self.unit(self.partial)]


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


@dataclass
class Ops:
    """The programs whose weights have a layout of their own."""

    experts: FeedForwardOp  # of a prefill pass
    step_experts: FeedForwardOp
    w_in: DramLinear  # all projections of the attention's inputs in a step
    w_out: DramLinear
    columns: Columns  # of the output of `w_in`
    place: Placement


def make_ops(place: Placement, cfg: Config, tp: int) -> Ops:
    """The programs for this model on `tp` chips."""

    def experts(columns: int, listed: int | None) -> FeedForwardOp:
        return FeedForwardOp(
            place,
            cfg.hidden_size,
            cfg.intermediate_size // tp,
            columns,
            ttnn.bfloat4_b,
            ttnn.MathFidelity.LoFi,
            gate_cap=cfg.mlp_gate_softcap,
            compact_down=True,
            listed=listed,
            apart=True,
        )

    heads, kv = cfg.num_attention_heads // tp, cfg.num_key_value_heads // tp
    dt = cfg.head_dim // TILE
    # Blocks of IN_COLS columns multiply one input each, so each stream starts with a block.
    k = padded(2 * heads * (dt + 1))
    v = k + padded(kv * dt + 1)
    end = v + padded(kv * dt + 1)
    wide = heads * dt
    at = Columns(
        heads=heads,
        kv_heads=kv,
        dt=dt,
        q=0,
        gate=wide,
        r=2 * wide,
        sink=2 * wide + heads,
        k=k,
        k_change=k + kv * dt,
        v=v,
        v_change=v + kv * dt,
    )
    uses = [int(b >= k) + int(b >= v) for b in range(0, end, IN_COLS)]
    total = cfg.n_routed_experts
    return Ops(
        experts(total, None),
        experts(padded(total + 1 + cfg.num_experts_per_tok, TILE), total + 1),
        DramLinear(place, cfg.hidden_size, end * TILE, IN_COLS, KV, uses=uses),
        DramLinear(place, wide * TILE, cfg.hidden_size, OUT_COLS, KV, exchange=True),
        at,
        place,
    )


def padded(size: int, unit: int = IN_COLS) -> int:
    """The next multiple of the unit."""
    return -(-size // unit) * unit


class Layer:
    """The weights of a layer."""

    def __init__(
        self, i: int, ckpt: Checkpoint, load: WeightLoader, ops: "Ops", tp: int
    ) -> None:
        """Upload the weights, or read them from the cache."""
        self.index = i
        self.cfg = cfg = ckpt.config
        self.local = cfg.is_local(i)
        op = ops.experts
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
        # The same projections for a step, where one program streams all of them.
        at = ops.columns

        def own(x: torch.Tensor, chip: int) -> torch.Tensor:
            return x.chunk(tp, -1)[chip]

        def w_in() -> list[torch.Tensor]:
            every = from_q()[0, 0]
            streams = []
            for s in "kv":
                w = get(f"{p}attn.w{s}_dv.weight").T
                if self.local:
                    change = torch.zeros(hidden, TILE * tp)
                else:
                    terms = 2 * TAPS + 1
                    w2 = get(f"{p}attn.{s}_sconv.weight_proj").T * terms**-0.5
                    change = torch.cat(
                        [
                            torch.nn.functional.pad(
                                own(w2, c), (0, TILE - w2.shape[1] // tp)
                            )
                            for c in range(tp)
                        ],
                        -1,
                    )
                streams.append((w, change))
            out = []
            for c in range(tp):
                full = torch.zeros(hidden, ops.w_in.n)
                for first, w in [
                    (at.q, own(every, c)),
                    (at.k, own(streams[0][0], c)),
                    (at.k_change, own(streams[0][1], c)),
                    (at.v, own(streams[1][0], c)),
                    (at.v_change, own(streams[1][1], c)),
                ]:
                    full[:, first * TILE : first * TILE + w.shape[1]] = w
                out.append(full)
            return out

        self.w_in = ops.w_in.upload(load, f"L{i}.w_in_step", w_in)
        self.w_out = ops.w_out.upload(
            load,
            f"L{i}.w_out_step",
            lambda: list(get(p + "attn.wo_ud.weight").T.chunk(tp, 0)),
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

        self.router_shards = put(
            "router_shards",
            lambda: router_shards(get(p + "mlp.gate.weight").T, 1),
            memory_config=ops.place.shard_memory_config(hidden // TILE // PARTS),
        )

        def gate_up() -> torch.Tensor:
            w = ckpt.experts(i, "w13")
            gate = w[:, 0::2] / cfg.mlp_gate_softcap
            return gate_up_units(
                torch.cat([gate, w[:, 1::2] / cfg.mlp_up_softcap], 1), load.tp
            )

        def down() -> torch.Tensor:
            cap = cfg.mlp_gate_softcap * cfg.mlp_up_softcap
            w = ckpt.experts(i, "w2") * cap
            return down_blocks(w, load.tp, op.down_stride, op.down_shift)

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
                ("down_apart", down, op.d_tiles),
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
        *,
        drafter: bool = False,
    ) -> None:
        """Load the weights and reserve the state of the convolutions. `reserve` adds the KV cache."""
        self.mesh, self.lanes, self.snapshots = mesh, lanes, snapshots
        self.max_tokens = max_tokens
        self.pool: KvPool | None = None
        self.cfg = cfg = ckpt.config
        self.place = place = Placement(mesh)
        tp = mesh.get_num_devices()
        load = WeightLoader(mesh, cache_root / f"{ckpt.cache_name}-tp{tp}-bfp4")
        self.ops = make_ops(place, cfg, tp)
        self.visits = cfg.visits
        self.layers = {
            i: Layer(i, ckpt, load, self.ops, tp)
            for i in sorted({v.layer for v in self.visits})
        }
        self.states = [
            VisitState(self.layers[v.layer], mesh, lanes, snapshots)
            for v in self.visits
        ]
        self.route_scale = self.put(
            torch.full((1, 1, 1, cfg.n_routed_experts), cfg.route_scale), layout=RM
        )
        self.step_scale = self.put(
            torch.full((1, 1, 1, self.ops.step_experts.experts), cfg.route_scale),
            layout=RM,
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

        def unembed() -> torch.Tensor:
            w = ckpt.get("unembed.weight").float()
            w[cfg.unpadded_vocab_size :] = 0
            return w

        shape = (cfg.vocab_size, cfg.hidden_size)
        self.head = Head(
            place,
            load,
            shape,
            unembed,
            name="unembed",
            tokens=cfg.unpadded_vocab_size,
            keep=KEPT_LOGITS,
        )
        self.drafter = Drafter(place, ckpt, load) if drafter else None
        # Whether each visit reads a window only, and then each layer of the drafter.
        self.locals = [cfg.is_local(v.layer) for v in self.visits]
        if self.drafter:
            self.locals += self.drafter.locals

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
        self.pool = KvPool(
            self.mesh, self.cfg, self.locals, self.lanes, self.max_tokens, blocks
        )
        return self.pool

    def reserve_all(self) -> None:
        """Allocate a KV cache that holds `max_tokens` positions of every lane, without vLLM."""
        window = self.cfg.sliding_window_size + PASS_ROWS
        blocks = KvPool.needed(self.locals, self.lanes, self.max_tokens, window)
        self.reserve(blocks).assign(self.max_tokens, window)

    def logits(self, hidden: ttnn.Tensor, row: int, count: int = 1) -> torch.Tensor:
        """Soft-capped logits [count, V] of the real vocabulary for rows of a pass that share a tile, or of a step."""
        tile, rows, high = 0, hidden, tile_rows(hidden)
        if hidden.layout == ttnn.TILE_LAYOUT:
            tile = row // TILE * TILE
            rows = ttnn.slice(
                hidden,
                [0, 0, tile, 0],
                [1, 1, tile + TILE, hidden.shape[3]],
                memory_config=DRAM,
            )
        out = self.head.program.allocate_logits(high)
        self.head.program(rows, self.head.weight, out)
        host = ttnn.to_torch(
            out, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1)
        )
        first = row - tile
        logits = host.float()[
            0, 0, first : first + count, : self.cfg.unpadded_vocab_size
        ]
        return self.soft_cap(logits)

    def soft_cap(self, logits: torch.Tensor) -> torch.Tensor:
        """The last step of the head."""
        cap = self.cfg.final_logit_softcapping
        return torch.tanh(logits / cap) * cap

    # -- passes ------------------------------------------------------------------

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Normalized embeddings [1, 1, T, H]."""
        x = self.embed_weight[ids].float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        return (x * self.embed_norm)[None, None]

    def tau(self, positions: torch.Tensor) -> torch.Tensor:
        """[T]: the score scale of the global layers, which grows with the context."""
        past = (positions + 1) / self.cfg.log_scaling_n_floor
        return 1 + self.cfg.log_scaling_alpha * past.clamp(min=1).log()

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
            self.put(self.tau(torch.arange(base, base + rows)).view(1, 1, -1, 1)),
            rows,
            self.angles(torch.arange(base, base + rows)),
        )
        return self.forward(self.put(self.embed(padded)), at)[0]

    def angles(self, positions: torch.Tensor) -> Angles | None:
        """The rotations of the drafter for the rows of a pass."""
        if self.drafter is None:
            return None
        cos, sin = self.drafter.rope(positions)
        return self.put(cos), self.put(sin)

    def forward(
        self, x: ttnn.Tensor, at: Pass
    ) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
        """Run every visit. Returns the normalized output, and what `Drafter.context` gives.

        x and the output [1, 1, T, H] are tiles, or `row_tiles` in a step.
        """
        cfg, step = self.cfg, at.step_rows is not None

        def step_unit(x: ttnn.Tensor) -> ttnn.Tensor:
            return self._read_one([x], self.output_query, self.unit)

        unit = step_unit if step else self.unit
        visit_ = self._step_visit if step else self._visit
        stream = Stream(x, unit)
        prelude, bank = stream, None
        features: list[ttnn.Tensor] = []
        assert self.pool is not None, "reserve the KV cache first"
        for visit, state, cache in zip(
            self.visits, self.states, self.pool.visits, strict=False
        ):
            if visit.layer == cfg.core_start:
                if visit.loop == 0:
                    prelude = Stream(stream.partial, unit, list(stream.blocks))
                else:
                    bank = stream.sources()[len(prelude.blocks) + 1 :]
                    stream = Stream(prelude.partial, unit, list(prelude.blocks))
            if visit.layer == cfg.core_end:
                bank = None
            if self.drafter and visit.number in FEATURES:
                features.append(stream.partial)
            with scope(f"visit {visit.number}"):
                visit_(visit, state, cache, stream, bank, at)
        with scope("output"):
            if step:
                sources = [*stream.blocks, stream.partial]
                out = self._read_one(sources, self.output_query, self.norm)
            else:
                out = self.norm(mix(stream.sources(), self.output_query)[0])
        if self.drafter is None or at.angles is None:
            return out, None
        with scope("draft context"):
            features.append(out)
            if step:
                features = [from_rows(self.place, x) for x in features]
            before = self.drafter.context(
                features,
                self.pool.visits[len(self.visits) :],
                at.angles,
                at.parts,
                self.pool.tables,
                self.lanes,
            )
        return out, before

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
        if bank is not None:
            messages = mix(bank, layer.messages)
        with scope("read"):
            if layer.attn_queries is None:
                inputs = [layer.attn_norms[0](stream.partial)] * 3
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
            stream.partial = ttnn.add(stream.partial, attended, memory_config=DRAM)
        with scope("read"):
            x = mix(stream.sources(), layer.mlp_query)[0]
            if messages is not None:
                x = self._blend(layer, "mlp", x, messages[3])
            x = layer.mlp_norm(x)
        with scope("experts"):
            out = self.experts(layer, x)
            out = self.convolve(out, state.mlp, layer.mlp_taps, at)
        stream.partial = ttnn.add(stream.partial, out, memory_config=DRAM)

    def _step_visit(
        self,
        visit: Visit,
        state: VisitState,
        cache: Cache,
        stream: Stream,
        bank: list[ttnn.Tensor] | None,
        at: Pass,
    ) -> None:
        """`_visit` for the `row_tiles` of a step."""
        cfg, layer, ops = self.cfg, self.layers[visit.layer], self.ops
        assert self.pool is not None
        assert at.step_rows is not None
        pages, lanes = self.pool.tables, self.lanes
        with scope("read"):
            if layer.attn_queries is None:
                norm = layer.attn_norms[0]
                inputs = [self._read_one([stream.partial], self.output_query, norm)]
            else:
                inputs = self._read(layer, stream, bank)
        with scope("attention"):
            flat = ops.w_in(inputs, layer.w_in)
            prepared = prepare_heads(
                flat,
                ops.columns,
                Limits(cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold),
                cache,
                state.kv,
                layer.kv_taps,
                at.parts,
                pages,
                lanes,
                None if layer.local else at.tau,
                change=not layer.local,
            )
            out = attend_rows(
                prepared,
                flat,
                ops.columns,
                cache,
                layer.table,
                at.parts,
                pages,
                lanes,
                at.step_rows,
            )
            out = ops.w_out(out, layer.w_out)
            starts = visit.layer % cfg.n_layers_per_attn_res_block == 0
            if starts:
                stream.blocks.append(stream.unit(stream.partial))
            stream.partial = advance(
                None if starts else stream.partial,
                out,
                state.attn,
                layer.attn_taps,
                at.parts,
                lanes,
            )
        with scope("read"):
            x = self._read(layer, stream, bank, mlp=True)[0]
        with scope("experts"):
            routing = self._route_step(layer, x, at)
            out = ops.step_experts(x, routing, layer.gate_up, layer.down)
            stream.partial = advance(
                stream.partial, out, state.mlp, layer.mlp_taps, at.parts, lanes
            )

    def _route_step(self, layer: Layer, x: ttnn.Tensor, at: Pass) -> ttnn.Tensor:
        """The weights of the experts and their list for every row of a step."""
        cfg, place = self.cfg, self.place
        assert at.positions is not None
        router = DecodeRouter(
            x,
            layer.router_shards,
            self.step_scale,
            at.positions,
            cfg.num_experts_per_tok,
            ranked=cfg.n_routed_experts,
            listed=self.ops.step_experts.listed,
            bias=layer.router_bias,
            cores=[place.cores(cfg.n_routed_experts // TILE + tile_rows(x))]
            * len(place.chips),
        )
        place.run(
            [*router.io(), router.out], lambda chip, *_: router.program(place, chip)
        )
        return router.out

    @staticmethod
    def _read_one(
        sources: list[ttnn.Tensor], query: ttnn.Tensor, norm: Norm
    ) -> ttnn.Tensor:
        """Mix the sources of a step, of which the last is not normalized yet, and norm the sum."""
        return read(sources, None, query, [Read(0, norm.tiles)])[0]

    def convolve(
        self,
        x: ttnn.Tensor,
        state: ttnn.Tensor,
        taps: ttnn.Tensor,
        at: Pass,
        change: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """`convolve` with the lanes of the model."""
        return convolve(x, state, taps, at.parts, self.lanes, change)

    def _read(
        self,
        layer: Layer,
        stream: Stream,
        bank: list[ttnn.Tensor] | None,
        *,
        mlp: bool = False,
    ) -> list[ttnn.Tensor]:
        """The inputs of the attention (one, or q, k and v), or the one of the experts, in a step."""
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
        return read([*stream.blocks, stream.partial], bank, queries, reads)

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
            at.parts,
            pages,
            lanes,
        )
        out = ttnn.experimental.nlp_concat_heads(out, memory_config=DRAM)
        out = linear(ttnn.multiply(out, ttnn.sigmoid(gate)), layer.w_o)
        return pair_reduce(self.place, out)

    def experts(self, layer: Layer, x: ttnn.Tensor) -> ttnn.Tensor:
        """Sum each row's experts."""
        cfg = self.cfg
        logits = linear(x, layer.router, F32)
        keys = ttnn.add(ttnn.sigmoid(logits), layer.router_bias)
        both = ttnn.concat([keys, ttnn.log_sigmoid(logits)], -1, memory_config=DRAM)
        experts, top_k = cfg.n_routed_experts, cfg.num_experts_per_tok
        routes = route(both, self.route_scale, top_k, ranked=experts, values_at=experts)
        op = self.ops.experts
        out = routed_experts(op, x, routes, layer.gate_up, layer.down, top_k)
        return pair_reduce(self.place, out)

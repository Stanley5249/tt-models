"""Inkling 2 Mini on an N300, as TTNN ops around two programs of its own.

Prefill and decode run the same code. A pass is a tile tensor of rows, and a `Pass` says which
position of which sequence every row holds. A prefill pass holds consecutive positions of one sequence.
A decode step holds one position of every sequence, sequence b in row b.

Both chips compute the attention. Each chip holds half of every expert and they add their halves.

Names follow `reference.py`, which explains the architecture.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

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
from tt_models.common.ops.router import route
from tt_models.common.timeline import scope
from tt_models.models.inkling2.checkpoint import Checkpoint
from tt_models.models.inkling2.config import Visit
from tt_models.models.inkling2.ops.attend import (
    KV,
    Part,
    Ring,
    attend,
    distance_table,
    parts_page,
    span,
    step,
    store,
)
from tt_models.models.inkling2.ops.convolve import convolve_step
from tt_models.models.inkling2.ops.read import Message, Read, read
from tt_models.models.inkling2.ops.rows import from_rows, spread, to_rows

PASS_ROWS = 256  # most rows of a prefill pass
WIDTH = 4  # taps of every convolution: this token and the LAGS before it
LAGS = WIDTH - 1
STATE = LAGS * TILE  # rows of a convolution state: row (lag - 1) * 32 + slot
MAX_SLOTS = 16
EPSILON = 1e-6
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


def history(
    parts: list[Part], rows: int, start: int, end: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the convolution inputs of a prefill pass from [state rows | pass rows].

    Returns [4 T, 96 + T], the rows that each token reads at lags 0 to 3, and [96, 96 + T], the next state.
    """
    slot, base = parts[0].slot, start // TILE * TILE
    reads = torch.zeros(WIDTH * rows, STATE + rows)
    keep = torch.eye(STATE, STATE + rows)
    keep[slot::TILE] = 0

    def source(position: int) -> int | None:
        if position < 0:
            return None
        if position >= start:
            return STATE + position - base
        return (start - position - 1) * TILE + slot

    for position in range(start, end):
        for lag in range(WIDTH):
            if (column := source(position - lag)) is not None:
                reads[lag * rows + position - base, column] = 1
    for lag in range(1, WIDTH):
        if (column := source(end - lag)) is not None:
            keep[(lag - 1) * TILE + slot, column] = 1
    return reads, keep


def step_history(positions: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Like `history`, for a decode step of one tile row."""
    reads = torch.zeros(WIDTH * TILE, STATE + TILE)
    keep = torch.eye(STATE, STATE + TILE)
    for slot, position in enumerate(positions):
        if position < 0:
            continue
        reads[slot, STATE + slot] = 1
        for lag in range(1, WIDTH):
            older = (lag - 1) * TILE + slot
            if position >= lag:
                reads[lag * TILE + slot, older] = 1
            keep[older] = 0
            keep[older, STATE + slot if lag == 1 else older - TILE] = 1
    return reads, keep


@dataclass
class Pass:
    """The device inputs of a pass, besides its embeddings."""

    parts: ttnn.Tensor  # the records of kernels/rows.hpp
    reads: ttnn.Tensor
    keep: ttnn.Tensor
    tau: ttnn.Tensor  # [1, 1, T, 1]: the score scale of the global layers
    rows: int
    users: int | None  # of a decode step

    @property
    def memory(self) -> ttnn.MemoryConfig:
        """Where the residual stream lies."""
        return DRAM if self.users is None else ttnn.L1_MEMORY_CONFIG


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


class Convolution:
    """A causal convolution over four tokens, and the state of every visit that uses it."""

    def __init__(self, taps: ttnn.Tensor, state: ttnn.Tensor) -> None:
        """taps [1, 4, 1, C] by lag. state [1, 1, 96, C]."""
        self.taps = taps
        self.state = state

    def __call__(
        self, x: ttnn.Tensor, at: Pass, change: ttnn.Tensor | None = None
    ) -> ttnn.Tensor:
        """Convolve x [1, 1, T, C] and advance the state. change [1, 4, T, C] adds to the taps."""
        if at.users is not None and change is None:
            return convolve_step(x, self.state, self.taps, at.parts)
        window = ttnn.concat([self.state, x], 2, memory_config=DRAM)
        kwargs = {"compute_kernel_config": HIFI3, "memory_config": DRAM, "dtype": BF16}
        lags = ttnn.matmul(at.reads, window, **kwargs)
        lags = ttnn.reshape(lags, [1, WIDTH, at.rows, x.shape[3]])
        taps = self.taps if change is None else ttnn.add(change, self.taps)
        out = weighted(lags, taps, at.memory)
        ttnn.matmul(at.keep, window, optional_output_tensor=self.state, **kwargs)
        return out


class Layer:
    """The weights of a layer."""

    def __init__(
        self, i: int, ckpt: Checkpoint, load: WeightLoader, op: FeedForwardOp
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
            **kwargs: ttnn.Layout,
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

        # One projection gives the queries, r, the sinks and the gates. Each head's r and sink
        # fill a tile column of their own.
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
            return torch.cat([q, get(a + "gate_attn.weight"), r, sink]).T[None, None]

        self.w_q = put("w_q", from_q, KV)
        self.w_k, self.w_v = (
            put(f"w_{s}", lambda s=s: get(f"{p}attn.w{s}_dv.weight").T[None, None], KV)
            for s in "kv"
        )
        self.w_o = put("w_o", lambda: get(p + "attn.wo_ud.weight").T[None, None], KV)
        self.table = put(
            "distance_table",
            lambda: distance_table(
                get(p + "attn.rel_logits_proj.proj"), local=self.local
            )[None, None],
            KV,
        )

        def static(name: str) -> torch.Tensor:
            # the checkpoint has the oldest token first
            return taps(get(name).squeeze(1).flip(1).T, WIDTH + 1)

        if self.local:
            self.kv_taps = put(
                "kv_taps",
                lambda: torch.cat(
                    [static(f"{p}attn.{s}_sconv.weight") for s in "kv"], -1
                ),
            )
            self.w_change: list[ttnn.Tensor] | None = None
        else:
            self.kv_taps = put(
                "kv_taps",
                lambda: torch.cat(
                    [
                        taps(get(f"{p}attn.{s}_sconv.static_w"), 2 * WIDTH + 1)
                        for s in "kv"
                    ],
                    -1,
                ),
            )
            self.w_change = [
                put(
                    f"w_change_{s}",
                    lambda s=s: get(f"{p}attn.{s}_sconv.weight_proj").T[None, None],
                )
                for s in "kv"
            ]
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
    return (w * terms**-0.5).view(1, WIDTH, 1, -1)


class VisitState:
    """What a visit keeps of every sequence: its keys and values and the last inputs of its convolutions."""

    def __init__(
        self, layer: Layer, mesh: ttnn.MeshDevice, slots: int, tokens: int
    ) -> None:
        """Reserve it for `slots` sequences of up to `tokens` positions."""
        cfg = layer.cfg
        if layer.local:
            tokens = min(tokens, cfg.sliding_window_size + TILE + PASS_ROWS)
        self.ring = Ring.allocate(
            mesh,
            slots,
            cfg.num_key_value_heads,
            tokens,
            cfg.head_dim,
            local=layer.local,
        )

        def state(channels: int) -> ttnn.Tensor:
            return ttnn.zeros(
                [1, 1, STATE, channels], BF16, ttnn.TILE_LAYOUT, mesh, DRAM
            )

        kv = 2 * cfg.num_key_value_heads * cfg.head_dim
        self.kv = Convolution(layer.kv_taps, state(kv))
        self.attn = Convolution(layer.attn_taps, state(cfg.hidden_size))
        self.mlp = Convolution(layer.mlp_taps, state(cfg.hidden_size))


class Inkling2:
    """The text model with a fixed number of sequence slots."""

    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        ckpt: Checkpoint,
        cache_root: Path = Path("cache"),
        slots: int = 4,
        max_tokens: int = 8192,
        visits: int | None = None,
    ) -> None:
        """Load the weights and reserve the sequences' memory. visits: stop after so many."""
        if slots > MAX_SLOTS:
            raise ValueError(f"at most {MAX_SLOTS} slots")
        self.mesh, self.slots = mesh, slots
        self.max_tokens = max_tokens = -(-max_tokens // TILE) * TILE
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
        self.visits = cfg.visits[:visits]
        self.layers = {
            i: Layer(i, ckpt, load, self.op)
            for i in sorted({v.layer for v in self.visits})
        }
        self.states = [
            VisitState(self.layers[v.layer], mesh, slots, max_tokens)
            for v in self.visits
        ]
        self.ones = self.put(torch.ones(1, 1, TILE, TILE), KV)
        self.route_scale = self.put(
            torch.full((1, 1, 1, cfg.n_routed_experts), cfg.route_scale), layout=RM
        )
        self.head_change = self._head_change()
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

    def _head_change(self) -> ttnn.Tensor:
        """[1, 4, 64, 2048]: spread each head's change of a tap over the head's channels."""
        cfg = self.cfg
        heads, dim = 2 * cfg.num_key_value_heads, cfg.head_dim
        out = torch.zeros(1, WIDTH, heads * WIDTH, heads * dim)
        for lag in range(WIDTH):
            for h in range(heads):
                out[0, lag, h * WIDTH + lag, h * dim : (h + 1) * dim] = 1
        return self.put(out * (2 * WIDTH + 1) ** -0.5)

    def logits(self, hidden: ttnn.Tensor, row: int) -> torch.Tensor:
        """Soft-capped logits of the real vocabulary for a row of a pass's output."""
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
        logits = host.float()[0, 0, row - tile, : self.cfg.unpadded_vocab_size]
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

    def prefill(self, slot: int, ids: torch.Tensor, start: int = 0) -> ttnn.Tensor:
        """Compute positions [start, start + len(ids)) of a sequence whose state ends at `start`.

        At most a pass. Returns the output [1, 1, T, H], whose row 0 is position start // 32 * 32.
        """
        base, end = start // TILE * TILE, start + len(ids)
        rows = -(-(end - base) // TILE) * TILE
        if rows > PASS_ROWS or end > self.max_tokens:
            raise ValueError(f"positions [{start}, {end}) do not fit a pass")
        parts = span(slot, start, end)
        padded = torch.zeros(rows, dtype=torch.long)
        padded[start - base : end - base] = ids
        reads, keep = history(parts, rows, start, end)
        at = Pass(
            self.put(parts_page(parts), ttnn.uint32, RM),
            self.put(reads[None, None]),
            self.put(keep[None, None]),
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
        for visit, state in zip(self.visits, self.states, strict=True):
            if visit.layer == cfg.core_start:
                if visit.loop == 0:
                    prelude = Stream(stream.partial, self.unit, list(stream.blocks))
                else:
                    bank = stream.sources()[len(prelude.blocks) + 1 :]
                    stream = Stream(prelude.partial, self.unit, list(prelude.blocks))
            if visit.layer == cfg.core_end:
                bank = None
            with scope(f"visit {visit.number}"):
                self._visit(visit, state, stream, bank, at)
        with scope("output"):
            return self.norm(mix(stream.sources(), self.output_query)[0])

    def _visit(
        self,
        visit: Visit,
        state: VisitState,
        stream: Stream,
        bank: list[ttnn.Tensor] | None,
        at: Pass,
    ) -> None:
        cfg, layer = self.cfg, self.layers[visit.layer]
        messages = None
        if bank is not None and at.users is None:
            messages = mix(bank, layer.messages)
        with scope("read"):
            if layer.attn_queries is None:
                inputs = [layer.attn_norms[0](stream.partial)] * 3
            elif at.users is not None:
                inputs = self._read(layer, stream, bank, at.users)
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
            attended = state.attn(self.attention(layer, state, inputs, at), at)
        if visit.layer % cfg.n_layers_per_attn_res_block == 0:
            stream.blocks.append(self.unit(stream.partial))
            stream.partial = attended
        else:
            stream.partial = ttnn.add(stream.partial, attended, memory_config=at.memory)
        with scope("read"):
            if at.users is not None:
                x = self._read(layer, stream, bank, at.users, mlp=True)[0]
            else:
                x = mix(stream.sources(), layer.mlp_query)[0]
                if messages is not None:
                    x = self._blend(layer, "mlp", x, messages[3])
                x = layer.mlp_norm(x)
        with scope("experts"):
            out = state.mlp(self.experts(layer, x, at), at)
        stream.partial = ttnn.add(stream.partial, out, memory_config=at.memory)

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
        self, layer: Layer, state: VisitState, inputs: list[ttnn.Tensor], at: Pass
    ) -> ttnn.Tensor:
        """Attend with the normalized q, k and v inputs. Stores the keys and values."""
        cfg = self.cfg
        heads, kv_heads, dim = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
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
            change = [
                linear(x, w) for x, w in zip((xk, xv), layer.w_change, strict=True)
            ]
            change = ttnn.repeat(ttnn.concat(change, -1), [1, WIDTH, 1, 1])
            change = ttnn.matmul(change, self.head_change, compute_kernel_config=HIFI3)
        kv = state.kv(ttnn.concat(kv, -1, memory_config=DRAM), at, change)
        kv = split_heads(kv, 2 * kv_heads)
        k = ttnn.slice(kv, [0, 0, 0, 0], [1, kv_heads, at.rows, dim])
        v = ttnn.slice(kv, [0, kv_heads, 0, 0], [1, 2 * kv_heads, at.rows, dim])
        k, v = clip(k, cfg.qk_l2_clip_threshold), rms(v)
        store(state.ring, ttnn.typecast(k, KV), ttnn.typecast(v, KV), at.parts)
        out = attend(
            q,
            r,
            sink,
            state.ring,
            layer.table,
            self.ones,
            at.parts,
            single=at.users is not None,
        )
        out = ttnn.experimental.nlp_concat_heads(out, memory_config=DRAM)
        return linear(ttnn.multiply(out, ttnn.sigmoid(gate)), layer.w_o)

    def experts(self, layer: Layer, x: ttnn.Tensor, at: Pass) -> ttnn.Tensor:
        """Sum each row's experts."""
        cfg = self.cfg
        logits = linear(x, layer.router, F32)
        keys = ttnn.add(ttnn.sigmoid(logits), layer.router_bias)
        both = ttnn.concat([keys, ttnn.log_sigmoid(logits)], -1, memory_config=DRAM)
        experts, top_k = cfg.n_routed_experts, cfg.num_experts_per_tok
        routes = route(both, self.route_scale, top_k, ranked=experts, values_at=experts)
        if at.users is None:
            out = routed_experts(self.op, x, routes, layer.gate_up, layer.down, top_k)
            return pair_reduce(self.place, out)
        dense = spread(self.place, routes, at.parts, experts, top_k)
        rows = to_rows(self.place, x, at.users)
        out = self.op(rows, dense, layer.gate_up, layer.down)
        return from_rows(self.place, out)


def split_heads(x: ttnn.Tensor, heads: int) -> ttnn.Tensor:
    """[1, 1, T, heads * D] -> [1, heads, T, D] for a D of whole tiles."""
    return ttnn.experimental.nlp_create_qkv_heads(
        x, num_heads=heads, num_kv_heads=0, transpose_k_heads=False, memory_config=DRAM
    )[0]


class Decoder:
    """The traced decode step of all slots."""

    def __init__(self, model: Inkling2) -> None:
        """Allocate the inputs. Every slot starts idle."""
        self.model = model
        users = self.users = model.slots
        self.positions = [-1] * users
        self.inputs = {
            name: model.put(value, dtype, layout)
            for name, (value, dtype, layout) in self._host([0] * users).items()
        } | self._history(host=False)
        i = self.inputs
        self.at = Pass(i["parts"], i["reads"], i["keep"], i["tau"], TILE, users)
        self.trace: int | None = None
        self.best: ttnn.Tensor | None = None

    def _host(
        self, tokens: list[int]
    ) -> dict[str, tuple[torch.Tensor, ttnn.DataType, ttnn.Layout]]:
        """The inputs that change with every step."""
        ids = torch.zeros(TILE, dtype=torch.long)
        ids[: self.users] = torch.tensor(tokens)
        positions = torch.zeros(TILE)
        positions[: self.users] = torch.tensor(self.positions).clamp(min=0)
        tile = ttnn.TILE_LAYOUT
        return {
            "x": (self.model.embed(ids), BF16, tile),
            "tau": (self.model.tau(positions), BF16, tile),
            "parts": (parts_page(step(self.positions)), ttnn.uint32, RM),
        }

    def _history(self, *, host: bool) -> dict[str, ttnn.Tensor]:
        """The selections of the convolutions, which change when a slot starts or stops."""
        reads, keep = step_history(self.positions)
        return {
            "reads": self.model.put(reads[None, None], host=host),
            "keep": self.model.put(keep[None, None], host=host),
        }

    def _graph(self) -> ttnn.Tensor:
        hidden = self.model.forward(self.inputs["x"], self.at)
        with scope("head"):
            rows = to_rows(self.model.place, hidden, self.users)
            return self.model.lm_head(rows, self.model.unembed)

    def capture(self) -> None:
        """Compile the step, then record it. Every slot must be idle."""
        assert max(self.positions) < 0
        self._graph()
        mesh = self.model.mesh
        self.trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        self.best = self._graph()
        ttnn.end_trace_capture(mesh, self.trace, cq_id=0)

    def step(self, tokens: list[int], positions: list[int]) -> list[int]:
        """Feed a token at a position to every slot, -1 for an idle one. Returns the best next tokens."""
        near = [0 <= p < LAGS for p in (*positions, *self.positions)]
        changed = [p < 0 for p in positions] != [p < 0 for p in self.positions]
        self.positions = list(positions)
        updates = {
            name: self.model.put(value, dtype, layout, host=True)
            for name, (value, dtype, layout) in self._host(tokens).items()
        }
        if changed or any(near):
            updates |= self._history(host=True)
        for name, value in updates.items():
            ttnn.copy_host_to_device_tensor(value, self.inputs[name])
        if self.trace is None:
            self.best = self._graph()
        else:
            ttnn.execute_trace(self.model.mesh, self.trace, cq_id=0, blocking=False)
        assert self.best is not None
        # every chip's best (logit bits, token) of each user
        pairs = torch.stack(
            [
                ttnn.to_torch(t).to(torch.int64).view(-1, 2)[: self.users]
                for t in ttnn.get_device_tensors(self.best)
            ]
        )
        values = pairs[..., 0].to(torch.int32).view(torch.float32)
        chip = values.argmax(0)
        return pairs[chip, torch.arange(self.users), 1].tolist()

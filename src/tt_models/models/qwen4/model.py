"""Qwen4 decode on the device: up to `lanes` sequences per step, 1 to 8 tokens each, with MTP drafts.

The host looks up the step's token embeddings and n-gram rows, so a step starts from the
embeddings repeated over the residual streams and runs the 40 decoder layers. Each layer mixes the
streams into the block input (`HyperMix`), runs the GDN or QSA block, mixes again with the block
output injected, and runs the MoE block, whose output the next mix injects. The final mixer feeds
the LM head. The residual streams stay replicated on both chips; the blocks split their heads and
experts over the chips and exchange partial sums. Layer 1 also adds the PLE block's n-gram features.

A step of L lanes and T rows per lane runs L * T rows: lane b's rows are bT .. bT + T - 1, the
tokens of its sequence from its position on. Every lane has GDN and PLE states of its own
(`states[b]`), and its attention caches live in blocks of shared paged caches (`Lane.table`), so a
step runs the sequences of several requests at once. Rows a lane does not fill, and lanes without
rows, are inactive: they write no cache or state and route to no expert.

The MTP layer (`Drafter`) drafts the token after the next from the target's residual streams and the
next token, and further tokens from its own residual streams and its last draft. A target step
verifies the last token and its drafts as rows; the next step keeps the rows of the recurrent
states up to the first wrong draft (see `Step.meta`).

`snapshot` copies the recurrent state of a lane into buffers that `allocate_snapshots` allocates,
and `restore` brings it back into a lane whose attention caches hold the snapshot's tokens.
"""

import ctypes
import json
import os
import time
import warnings
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

import torch
import ttnn
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from tt_models.models.gemma4.common import HIFI3, TILE, WeightLoader
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.gemma4.ops.prefetch import RING_SLOTS, Item, Prefetcher
from tt_models.models.gemma4.ops.program import row_tiles, tile_rows
from tt_models.models.qwen4 import sampling
from tt_models.models.qwen4.attention import (
    DENSE_TOKENS,
    GRID,
    Attention,
    AttentionOps,
    PrefillRows,
    rope_rows,
)
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.head import Head
from tt_models.models.qwen4.linear_attention import (
    LinearAttention,
    LinearAttentionOps,
    fetched,
)
from tt_models.models.qwen4.moe import Moe, MoeOps
from tt_models.models.qwen4.ops import qsa
from tt_models.models.qwen4.ops.gdn import GdnCache
from tt_models.models.qwen4.ops.hyper import (
    HyperMix,
    HyperWeights,
    copy_pages,
    pick_rows,
    to_row_tiles,
)
from tt_models.models.qwen4.ops.qsa import GROUP, KEY_DIM
from tt_models.models.qwen4.ple import HostPLE
from tt_models.models.qwen4.ple_block import (
    PARKED,
    PleBlock,
    from_streams,
    history_selector,
    to_streams,
)
from tt_models.models.qwen4.sampling import Sampling

GREEDY = Sampling(0.0, 0, 1.0, 0)

PREFIX = "model.language_model."
STEP_ROWS = (1, 2, 4, 8)  # tokens per lane of a step: tile heights
LANE_COUNTS = (1, 2, 4, 8)  # lanes of a step: L * T rows must fit a tile


# DRAM per chip that the warm-up keeps after the KV cache: the prefill programs' inputs, 49 MiB,
# and the step graphs' inputs and intermediates, 39 MiB with one lane and 57 MiB with four
WARMUP_DRAM = 82 << 20
WARMUP_DRAM_PER_LANE = 6 << 20
# The peak of a prefill pass of 1024 rows, by ttnn graph capture: 118 MiB at 8K and at 128K, since
# the sparse attention reads the caches in place. Free DRAM splits into blocks, hence the margin.
PASS_DRAM = 120 << 20
MARGIN_DRAM = 24 << 20
# the rows of a prefill pass, padded to the next of these
PREFILL_ROWS = (128, 256, 512, 1024)
PREFILL_MIN = 56  # rows below which decode steps of 8 rows beat a prefill pass
# positions past the sequence that a pass's padding may write
MARGIN = GRID + max(PREFILL_ROWS)
DRAFT_VOCAB = 65536  # drafts from more ids are not accepted more often
# prefetcher ring slots of steps of more than 8 rows, whose programs need more L1
WIDE_RING_SLOTS = 10
# the paged caches' data types, and their bytes per 1024 values (a tile)
DTYPES = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
KV_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}


def kv_dtypes(name: str) -> tuple:
    """The (k, v) cache dtypes of "bfp8": one type, since a step writes both in one update."""
    return DTYPES[name], DTYPES[name]


TRASH = 0  # the cache block that padding rows write, which no sequence uses


@dataclass
class Lane:
    """The sequence of a lane: its committed tokens and where its state stands."""

    table: list[int]  # the cache block of every block of positions
    tokens: list[int] = field(default_factory=list)
    keep: int = 0  # rows of its last target step that continue, not folded in yet
    last_rows: int = 0  # the rows per lane of that step
    ple_where: int = TILE  # the PLE state row of that step's first row (`keep_matrix`)

    @property
    def position(self) -> int:
        return len(self.tokens)


@dataclass
class Entry:
    """A lane's rows in a step: its tokens from its position on."""

    tokens: list[int]
    verify: bool = False  # the rows after the first are drafts to check
    next_token: int | None = None  # the known token after the rows, if any
    sampling: Sampling | None = (
        None  # how to pick the tokens after the rows; None is greedy
    )


@dataclass
class Step:
    """The device inputs of a step of L lanes of T rows each."""

    x: ttnn.Tensor  # the token embeddings, repeated over the streams, as `row_tiles`
    embed: ttnn.Tensor  # the token embeddings as [1, 1, 32, H] tiles (for the drafter)
    cur_pos: ttnn.Tensor  # int32 [L * T], -1 for inactive rows
    rope: tuple  # (cos table, sin table, uint32 [1, L * T] rows)
    idx_rope: tuple  # the indexer's cos and sin rows of the rows' positions
    group_rope: tuple  # the indexer's cos and sin rows of the first positions of the rows' groups
    page_table: ttnn.Tensor  # int32 [L * T, width]: the table of each row's lane
    lane_table: (
        ttnn.Tensor
    )  # int32 [L, width]: each lane's table (`page_table` when T = 1)
    meta: (
        ttnn.Tensor
    )  # GDN, per lane: how much of its last step continues, and whether it runs
    ple: ttnn.Tensor  # [1, 1, 32, E] n-gram embedding rows
    ple_keep: (
        ttnn.Tensor
    )  # PLE, per lane: the history after its last step (`keep_host`)
    pick: ttnn.Tensor  # drafter: uint32 [1, 1, 1, 32], lane b's last kept row
    lanes: int
    rows: int  # per lane
    blocks: int  # cache blocks of a sequence
    tables: list | None = None  # the host value of `page_table`
    # the host values of the other inputs, so that a write of the same values can be skipped
    written: dict = field(default_factory=dict)


@dataclass
class Snapshot:
    """A sequence state saved in a device slot or in host memory: see `Qwen4TT.snapshot`."""

    slot: int | None  # None: in `host`
    tokens: list[int]
    keep: int
    last_rows: int
    ple_where: int
    host: list[ttnn.Tensor] | None = None


@dataclass
class Pass:
    """The persistent device tensors of a prefill pass of T rows: the inputs that the host writes
    (`write_pass`) and the hand-offs between its traced segments and the attention blocks between
    them (see `Qwen4TT.prefill_pass`). Traces bake in addresses, so nothing here is reallocated."""

    rows: int  # T
    emb: ttnn.Tensor  # [1, 1, T, H] ROW_MAJOR: the rows' token embeddings
    after: (
        ttnn.Tensor
    )  # [1, 1, T, H] ROW_MAJOR: the embeddings of the token after each row
    mask: ttnn.Tensor  # [1, 1, T, 1]: 1 on the active rows
    tail: (
        ttnn.Tensor
    )  # [1, 1, 32, T]: row i < 3 picks the i-th of the last three active rows
    ple: ttnn.Tensor  # [1, 1, T, E] n-gram rows
    ple_last: ttnn.Tensor  # the PLE `history_selector` of the active rows
    cos: ttnn.Tensor  # [1, 1, T, dim] the rows' RoPE tables
    sin: ttnn.Tensor
    x: ttnn.Tensor  # [1, S, T, H]: the residual at a segment's end
    w: ttnn.Tensor | None  # [1, S, T, 1]: the injection weights of the attention output
    mixed: ttnn.Tensor  # [1, 1, T, H]: the attention block's input, then its output
    traces: list = field(
        default_factory=list
    )  # a trace id per segment, see `capture_passes`
    written: dict = field(
        default_factory=dict
    )  # host values of inputs, see `_write_pass`


def _lock(t: torch.Tensor):
    """Keep a host tensor in RAM: the decode loop reads it on the critical path, and a page that the
    kernel swapped out costs a disk read."""
    libc = ctypes.CDLL(None, use_errno=True)
    size = t.numel() * t.element_size()
    if libc.mlock(ctypes.c_void_p(t.data_ptr()), ctypes.c_size_t(size)) != 0:
        warnings.warn(f"mlock: {os.strerror(ctypes.get_errno())}", stacklevel=2)


def _free(*tensors):
    for t in tensors:
        if t is not None:
            t.deallocate(True)


def _pass_tensors(layer: "DecoderLayer", state: list) -> list[ttnn.Tensor]:
    """The tensors of a lane's layer state that a prefill pass reads and writes in its traced
    segments: a GDN layer's convolution history and recurrent state, and the PLE history."""
    out = []
    if layer.linear_attn is not None:
        out += [state[0].hist, state[0].state]
    if layer.ple is not None:
        out.append(state[-1])
    return out


def _pass_state(layer: "DecoderLayer", state: list) -> list:
    """A layer state for the traced segments of prefill passes: copies of `_pass_tensors`, in
    the structure of `DecoderLayer.new_state`. The GDN fields that a pass does not touch stay the
    lane's; an attention layer's raw-key ring stays None, since its block runs outside them."""
    out: list = []
    if layer.linear_attn is not None:
        g = state[0]
        out.append(replace(g, hist=ttnn.clone(g.hist), state=ttnn.clone(g.state)))
    else:
        out.append(None)
    if layer.ple is not None:
        out.append(ttnn.clone(state[-1]))
    return out


class DecoderLayer:
    def __init__(
        self,
        loader,
        weights: Weights,
        cfg,
        layer: str,
        key: str,
        linear: bool,
        ple: bool,
        ops: "Ops",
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

    def new_state(self) -> list:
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

    def new_kv(self, mesh, blocks: int, block_size: int):
        """The paged (k, v, indexer) caches of an attention layer, or None."""
        if self.self_attn is None:
            return None
        ops = self.ops.attention
        shapes = [(blocks, ops.n_kv, block_size, ops.dim)] * 2
        shapes.append((qsa.cache_blocks(blocks), 1, TILE, ops.idx_dim))
        dtypes = [*ops.kv_dtypes, ttnn.bfloat16]
        return tuple(
            ttnn.zeros(
                shape,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for shape, dtype in zip(shapes, dtypes, strict=True)
        )

    def decode(self, x, y, w, step: Step, states: list, kv):
        """x: the residual streams, y and w: the last MoE output and its injection weights (or None).
        states: the layer's state of each lane of the step; kv: its paged caches.
        Returns the next (x, y, w); frees the inputs."""
        hyper = self.ops.hyper
        if self.ple is not None:
            if y is not None:  # inject y first: the PLE gates on the whole residual
                mixed, x2, _ = hyper(x, self.attn_hyper, y, w)
                mixed.deallocate(True)
                _free(x, y, w)
                x, y, w = x2, None, None
            x2 = self.ple(x, step.ple, [s[-1] for s in states], step.ple_keep)
            x.deallocate(True)
            x = x2
        fetch = fetched(self.prefetcher, self.attn_item)
        mixed, x2, w1 = hyper(x, self.attn_hyper, y, w, **fetch)
        if x2 is not x:
            _free(x, y, w)
        if self.linear_attn is not None:
            out = self.linear_attn.decode(mixed, [s[0] for s in states], step.meta)
        else:
            assert self.self_attn is not None
            out = self.self_attn.decode(mixed, step, kv, [s[0] for s in states])
        mixed.deallocate(True)
        fetch = fetched(self.prefetcher, self.mlp_item)
        if hyper.can_route(tile_rows(x2)):
            route = partial(self.moe.router, cur_pos=step.cur_pos)
            mixed, x3, w2, router = hyper.route(
                route, x2, self.mlp_hyper, out, w1, **fetch
            )
        else:
            mixed, x3, w2 = hyper(x2, self.mlp_hyper, out, w1, **fetch)
            router = self.moe.route(mixed, step.cur_pos)
        _free(x2, out, w1)
        y = self.moe.decode(mixed, router)
        mixed.deallocate(True)
        return x3, y, w2

    def prefill_mix(self, x, y, w, batch: "Pass", state):
        """The first half of `prefill`: the PLE block if any and the mix into the block input.
        Returns (mixed, the residual, the block output's injection weights); frees the inputs."""
        hyper = self.ops.hyper
        if self.ple is not None:
            if y is not None:  # inject y first: the PLE gates on the whole residual
                mixed, x, _ = hyper.prefill(x, self.attn_hyper, y, w)
                _free(mixed, y, w)
                y = w = None
            x2 = self.ple.prefill(x, batch.ple, state[-1], batch.ple_last)
            x.deallocate(True)
            x = x2
        mixed, x2, w1 = hyper.prefill(x, self.attn_hyper, y, w)
        _free(y, w)
        return mixed, x2, w1

    def prefill_moe(self, x2, out, w1):
        """The second half of `prefill`: inject the block output `out` and run the MoE block.
        Returns the next (x, y, w); frees the inputs."""
        mixed, x3, w2 = self.ops.hyper.prefill(x2, self.mlp_hyper, out, w1)
        _free(out, w1)
        y = self.moe.prefill(mixed)
        mixed.deallocate(True)
        return x3, y, w2

    def prefill(self, x, y, w, batch: "Pass", state):
        """`decode` of a prefill pass of a GDN layer: x [1, S, T, H], y [1, 1, T, H],
        w [1, S, T, 1]. Attention layers run their block between `prefill_mix` and
        `prefill_moe` outside the pass's traces."""
        assert self.linear_attn is not None
        mixed, x2, w1 = self.prefill_mix(x, y, w, batch, state)
        out = self.linear_attn.prefill(mixed, state[0], batch.mask, batch.tail)
        mixed.deallocate(True)
        return self.prefill_moe(x2, out, w1)


class Ops:
    """The programs shared by the layers."""

    def __init__(self, place: Placement, cfg):
        self.place = place
        self.hyper = HyperMix(
            place, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank, cfg.rms_norm_eps
        )
        self.linear = LinearAttentionOps(place, cfg)
        self.attention = AttentionOps(place, cfg)
        self.moe = MoeOps(place, cfg)

    def upload_hyper(self, weights: Weights, p: str) -> HyperWeights:
        def get(name):
            return weights.tensor(p + name).float()

        inject = None
        if p + "block_inject_weight.weight" in weights.files:
            inject = get("block_inject_weight.weight")
        return self.hyper.upload(
            self.place.mesh,
            get("hc_norm.weight"),
            get("input_mix_weight_down.weight"),
            get("input_mix_weight_up.weight"),
            inject,
        )


def streams_linear(x: ttnn.Tensor, w: ttnn.Tensor) -> ttnn.Tensor:
    """x [1, S, R, K] @ w [K, N] as one matmul of S * R rows: as a batch of S, ttnn's matmul reads w
    S times. R is a multiple of 32, so both reshapes keep the tiles."""
    _, S, R, K = x.shape
    y = ttnn.matmul(ttnn.reshape(x, [1, 1, S * R, K]), w, compute_kernel_config=HIFI3)
    return ttnn.reshape(y, [1, S, R, y.shape[3]])


class Drafter:
    """The MTP layer: from the target's residual streams at position p and the embedding of the
    token at p + 1, the block input of a decoder layer of its own, whose final mix the shared LM
    head turns into the draft of the token at p + 2.

        x_s = fc_hidden(norm_hidden(streams)_s) + fc_embedding(norm_embedding(embedding))
    """

    def __init__(self, loader, weights: Weights, cfg, ops: Ops):
        self.ops = ops
        self.mesh = loader.mesh
        self.rings: list[ttnn.Tensor] = []  # each lane's raw-key ring of the indexer
        self.streams, self.hidden = cfg.hc_count, cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        S, H = self.streams, self.hidden
        self.layer = DecoderLayer(
            loader, weights, cfg, "mtp.layers.0.", "MTP", False, False, ops
        )
        self.final_hyper = ops.upload_hyper(weights, "mtp.hyper_connection_mixer.")

        def get(name):
            return weights.tensor("mtp." + name)

        def linear(name):
            return loader.put(
                f"MTP.{name}", lambda: get(name + ".weight").T, ttnn.bfloat8_b
            )

        self.fc_hidden, self.fc_embedding = linear("fc_hidden"), linear("fc_embedding")

        def gamma(name, shape):
            return loader.put(
                f"MTP.{name}",
                lambda: (1.0 + get(name + ".weight").float()).reshape(shape),
            )

        self.g_hidden = gamma("pre_fc_norm_hidden", (1, S, 1, H))
        self.g_embedding = gamma("pre_fc_norm_embedding", (1, 1, 1, H))
        # The residual streams of each lane's last draft, lane b in row b: the input of the next.
        self.h = ttnn.from_torch(
            torch.zeros(1, S, TILE, H),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def forward(self, streams, step: Step, kv, pick: bool):
        """streams: the target's residual `row_tiles` of the step's rows, or None to chain from the
        last drafts (`h`, one row per lane); step: the drafter's step of those rows, with the next
        tokens' embeddings. With `pick`, only the row `step.pick` selects of each lane goes on after
        the layer. Keeps the residual streams of those rows, one per lane, in `h`, and returns their
        final mix `row_tiles` for the LM head."""
        S, H = self.streams, self.hidden
        rows = step.lanes * step.rows
        hs = self.h if streams is None else to_streams(streams, S, H, rows)
        sq = ttnn.sum(ttnn.multiply(hs, hs), dim=-1, keepdim=True)
        inv = ttnn.rsqrt(
            ttnn.add(
                ttnn.multiply(ttnn.sum(sq, dim=1, keepdim=True), 1 / (S * H)), self.eps
            )
        )
        hn = ttnn.multiply(ttnn.multiply(hs, inv), self.g_hidden)
        branch = streams_linear(hn, self.fc_hidden)
        en = ttnn.multiply(
            ttnn.rms_norm(step.embed, epsilon=self.eps), self.g_embedding
        )
        emb = ttnn.matmul(en, self.fc_embedding, compute_kernel_config=HIFI3)
        x = from_streams(ttnn.add(branch, emb), S, H, rows)
        states = [[ring] for ring in self.rings[: step.lanes]]
        x, y, w = self.layer.decode(x, None, None, step, states, kv)
        if pick:
            picked = [
                pick_rows(self.ops.place, t, step.pick, step.lanes) for t in (x, y, w)
            ]
            _free(x, y, w)
            x, y, w = picked
        mixed, out, _ = self.ops.hyper(x, self.final_hyper, y, w)
        _free(x, y, w)
        hs = to_streams(out, S, H, step.lanes)
        out.deallocate(True)
        ttnn.copy(hs, self.h)
        hs.deallocate(True)
        return mixed

    def prefill_mix(self, streams, embed) -> ttnn.Tensor:
        """The block input of the drafter's layer for the rows of a prefill pass: streams, the
        target's residual [1, S, T, H] after the final mix; embed [1, 1, T, H], the embeddings of
        the next tokens. The drafts of these rows are not needed, so the layer stops at its
        attention's K and V (`Attention.fill`). Frees `streams`."""
        S, H = self.streams, self.hidden
        sq = ttnn.sum(ttnn.multiply(streams, streams), dim=-1, keepdim=True)
        inv = ttnn.rsqrt(
            ttnn.add(
                ttnn.multiply(ttnn.sum(sq, dim=1, keepdim=True), 1 / (S * H)), self.eps
            )
        )
        hn = ttnn.multiply(ttnn.multiply(streams, inv), self.g_hidden)
        streams.deallocate(True)
        branch = streams_linear(hn, self.fc_hidden)
        hn.deallocate(True)
        en = ttnn.multiply(ttnn.rms_norm(embed, epsilon=self.eps), self.g_embedding)
        emb = ttnn.matmul(en, self.fc_embedding, compute_kernel_config=HIFI3)
        x = ttnn.add(branch, emb)
        _free(branch, emb, en)
        mixed, _, w = self.ops.hyper.prefill(x, self.layer.attn_hyper)
        _free(x, w)
        return mixed


class Qwen4TT:
    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        snapshot: Path,
        cache_dir: Path,
        max_seq_len: int = 4096,
        block_size: int = 64,
        num_layers: int | None = None,
        mtp: bool = True,
        draft_vocab: int | None = DRAFT_VOCAB,
        lanes: int = 1,
        kv_blocks: int | None = None,
        kv_dtype: str = "bf16",
    ):
        """draft_vocab: the drafter ranks only the first `draft_vocab` token ids, which byte-level
        BPE orders by merge, so roughly by frequency. lanes: the sequences a step can run.
        kv_blocks: blocks of the paged caches, block 0 being `TRASH`. None gives every lane
        `max_seq_len` positions of its own; 0 leaves them to `allocate_kv` and the lanes' tables to
        the caller. kv_dtype: the paged caches' data type, as `kv_dtypes` reads it."""
        self.mesh = mesh
        raw = json.loads((snapshot / "config.json").read_bytes())["text_config"]
        self.cfg = cfg = Qwen4ExpTextConfig.from_dict(raw)
        self.weights = weights = Weights(snapshot)
        self.hidden = cfg.hidden_size
        self.vocab = cfg.vocab_size
        self.streams = cfg.hc_count
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        loader = WeightLoader(mesh, cache_dir)
        self.place = place = Placement(mesh)
        self.ops = ops = Ops(place, cfg)
        ops.attention.kv_dtypes = kv_dtypes(kv_dtype)
        self.num_layers = num_layers or cfg.num_hidden_layers
        ple = cfg.ple_layer_ids or []
        assert cfg.layer_types is not None
        self.layers = [
            DecoderLayer(
                loader,
                weights,
                cfg,
                f"{PREFIX}layers.{i}.",
                f"L{i}",
                cfg.layer_types[i] == "linear_attention",
                i + 1 in ple,
                ops,
            )
            for i in range(self.num_layers)
        ]
        # The layers up to the PLE layer use TTNN ops on the whole grid; the others run next to the
        # prefetcher, which streams their static weights on cores of its own.
        ple_layers = [i for i, layer in enumerate(self.layers) if layer.ple is not None]
        self.ple_at = min(
            ple_layers, default=0
        )  # the host writes the n-gram rows before it
        self.ple_block = self.layers[self.ple_at].ple if ple_layers else None
        self.split = 1 + max(ple_layers, default=-1)
        self.prefetcher = Prefetcher(place)
        for layer in self.layers[self.split :]:
            layer.plan(self.prefetcher)
        self.final_hyper = ops.upload_hyper(weights, PREFIX + "hyper_connection_mixer.")
        self.drafter = Drafter(loader, weights, cfg, ops) if mtp else None
        if self.drafter is not None:
            attn = self.drafter.layer.self_attn
            assert attn is not None
            self.drafter.rings = [attn.ring() for _ in range(lanes)]

        table = weights.tensor("lm_head.weight")
        # the target head keeps each row's largest logits, for sampled verification
        self.head = Head(place, loader, table, lists=True)
        self.draft_head = None
        if mtp:
            vocab = draft_vocab or self.vocab
            name = "lm_head_bfp4" + ("" if vocab == self.vocab else f"_{vocab}")
            self.draft_head = Head(
                place, loader, table[:vocab], ttnn.bfloat4_b, name, lists=True
            )
        # host RAM: a mapped table would fault on the first use of a token
        self.embeddings = weights.tensor(PREFIX + "embed_tokens.weight").clone()
        _lock(self.embeddings)
        self.embedding_rows = self.embeddings.view(torch.uint16).numpy()
        positions = max_seq_len + MARGIN
        self.ple_table = HostPLE(snapshot)
        self.logit_buffers = {}  # by rows
        self.traces = {}  # by graph: (trace id, outputs)
        self.buffers = {}  # see `_buffer`
        self.rope_tables: dict[int, list[torch.Tensor]] = {}  # see `rope_rows`
        self.host_buffers: list[list[ttnn.Tensor]] = []  # see `release`
        self.steps: dict[tuple[int, int], Step] = {}  # target steps by (lanes, rows)
        self.draft_steps: dict[tuple, Step] = {}
        # A table row covers a pass's padding past the sequence; chunked SDPA reads table rows of
        # a multiple of 32 bytes.
        blocks = -(-positions // block_size)
        self.table_width = blocks + (-blocks % 8)
        self.seq_blocks = -(-max_seq_len // block_size)
        self.states = [
            [layer.new_state() for layer in self.layers] for _ in range(lanes)
        ]
        self.lanes = [Lane(table=[]) for _ in range(lanes)]
        self.kv: list = []
        self.draft_kv = None
        if kv_blocks is None:
            # paged ops need tables no wider than the caches
            self.allocate_kv(max(1 + lanes * self.seq_blocks, self.table_width))
            for b, lane in enumerate(self.lanes):
                first = 1 + b * self.seq_blocks
                lane.table = list(range(first, first + self.seq_blocks))
        elif kv_blocks:
            self.allocate_kv(kv_blocks)
        self.attention_at = [
            i for i, layer in enumerate(self.layers) if layer.self_attn is not None
        ]
        self.passes: dict[int, Pass] = {}  # by rows, see `allocate_passes`
        self.pass_tables: tuple = ()
        self.pass_state: list[list[ttnn.Tensor]] = []
        self.allocate_passes()
        self.write_logits = False
        self.sparse = False  # the graphs of the last `run`, see `variants`
        self.pending = None  # the logits buffer of the last step and its lanes' rows
        # the lanes of the last step that wait for `finish`: (their entries, config, positions)
        self.held: tuple | None = None
        self.host_rows: dict[int, torch.Tensor] = {}  # their logits rows
        # each lane's last drafts with their proposals (`sampling.draw`), for the next verification
        self.proposals: dict[int, list[tuple[int, sampling.Proposal | None]]] = {}
        self.saved: list[
            list[ttnn.Tensor]
        ] = []  # snapshot buffers, see `allocate_snapshots`
        for b in range(lanes):
            self.reset(b)

    # -- state ---------------------------------------------------------------

    def _replicated(
        self, t, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory=None
    ):
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=memory or ttnn.DRAM_MEMORY_CONFIG,
        )

    def allocate_kv(self, blocks: int):
        """Allocate the paged caches of every attention layer: `blocks` blocks each."""
        self.kv = [
            layer.new_kv(self.mesh, blocks, self.block_size) for layer in self.layers
        ]
        if self.drafter is not None:
            self.draft_kv = self.drafter.layer.new_kv(
                self.mesh, blocks, self.block_size
            )

    def kv_bytes_per_block(self) -> int:
        """DRAM per chip of one block of every paged cache."""
        ops = self.ops.attention
        layers = sum(layer.self_attn is not None for layer in self.layers)
        layers += self.drafter is not None
        elements = layers * ops.n_kv * self.block_size * ops.dim
        kv = sum(elements * KV_BYTES[d] // 1024 for d in ops.kv_dtypes)
        return (
            kv + layers * TILE * ops.idx_dim
        )  # half a tile row of the indexer cache, BF16

    def _recurrent(self, lane: int) -> list[ttnn.Tensor]:
        """A lane's state besides the attention caches: GDN and PLE histories."""
        out = []
        for state in self.states[lane]:
            for t in state:
                out += vars(t).values() if isinstance(t, GdnCache) else [t]
        if self.drafter is not None:
            out.append(self.drafter.rings[lane])
        return out

    def reset(self, lane: int = 0):
        """Start a new sequence in a lane: zero its recurrent states in place, so that the traces
        keep their addresses. The attention caches need no zeros: steps read only the positions
        before them."""
        for t in self._recurrent(lane):
            ttnn.multiply(t, 0.0, output_tensor=t)
        self.lanes[lane] = Lane(table=self.lanes[lane].table)
        self.proposals.pop(lane, None)

    def set_table(self, lane: int, table: list[int]):
        """The cache blocks of a lane's positions, block_size positions per block."""
        self.lanes[lane].table = list(table)

    def pass_dram(self) -> int:
        """The DRAM per chip that a prefill pass needs."""
        return PASS_DRAM + MARGIN_DRAM

    def spare_dram(self) -> int:
        """The DRAM per chip that snapshot buffers and the KV cache leave: the warm-up's tensors
        and `pass_dram`."""
        return WARMUP_DRAM + WARMUP_DRAM_PER_LANE * len(self.lanes) + self.pass_dram()

    def allocate_snapshots(self, count: int, spare: int | None = None):
        """Allocate up to `count` snapshot buffers that leave more than `spare` bytes free,
        `spare_dram` by default."""
        if spare is None:
            spare = self.spare_dram()
        while len(self.saved) < count:
            buffers = [ttnn.clone(t) for t in self._recurrent(0)]
            if self._dram_free() <= spare:
                for t in buffers:
                    t.deallocate(True)
                return
            self.saved.append(buffers)

    def snapshot(self, slot: int | None, lane: int = 0) -> Snapshot:
        """Copy the sequence state of a lane into the buffers of `slot`, or into host memory if
        `slot` is None."""
        host = None
        if slot is None:
            # the read waits in the command queue behind the work before it, not on the host;
            # `restore` waits for it
            if self.host_buffers:
                host = self.host_buffers.pop()
                for src, dst in zip(self._recurrent(lane), host, strict=True):
                    ttnn.copy_device_to_host_tensor(src, dst, blocking=False)
            else:
                host = [
                    ttnn.from_device(t, blocking=False) for t in self._recurrent(lane)
                ]
        else:
            for src, dst in zip(self._recurrent(lane), self.saved[slot], strict=True):
                ttnn.copy(src, dst)
        s = self.lanes[lane]
        return Snapshot(slot, list(s.tokens), s.keep, s.last_rows, s.ple_where, host)

    def release(self, snap: Snapshot):
        """Keep the host buffers of a snapshot that is no longer used for the next one: a fresh
        112 MB costs about 35 ms of page faults."""
        if snap.host is not None:
            self.host_buffers.append(snap.host)
            snap.host = None

    def restore(self, snap: Snapshot, lane: int = 0):
        """Continue the sequence of `snap` in a lane, whose attention caches must hold its tokens."""
        if snap.host is not None:
            ttnn.synchronize_device(self.mesh)  # the host copy is complete
            for src, dst in zip(snap.host, self._recurrent(lane), strict=True):
                ttnn.copy_host_to_device_tensor(src, dst)
        else:
            assert snap.slot is not None
            for src, dst in zip(
                self.saved[snap.slot], self._recurrent(lane), strict=True
            ):
                ttnn.copy(src, dst)
        s = self.lanes[lane]
        s.tokens = list(snap.tokens)
        s.keep, s.last_rows, s.ple_where = snap.keep, snap.last_rows, snap.ple_where
        self.proposals.pop(lane, None)

    def move(self, src: int, dst: int):
        """Continue the sequence of lane `src` in lane `dst`; `src` keeps a copy."""
        for a, b in zip(self._recurrent(src), self._recurrent(dst), strict=True):
            ttnn.copy(a, b)
        s = self.lanes[src]
        self.lanes[dst] = replace(s, table=list(s.table), tokens=list(s.tokens))
        self.proposals[dst] = list(self.proposals.get(src, []))

    @property
    def tokens(self) -> list[int]:
        """The committed tokens of lane 0."""
        return self.lanes[0].tokens

    @property
    def position(self) -> int:
        return self.lanes[0].position

    # -- steps ---------------------------------------------------------------

    def new_step(self, lanes: int, rows: int) -> Step:
        """Device inputs of a step of `lanes` lanes of `rows` tokens each."""
        assert rows in STEP_ROWS
        assert lanes * rows <= TILE
        n = lanes * rows

        def zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT):
            return self._replicated(torch.zeros(shape), layout, dtype)

        ints, tile = ttnn.int32, ttnn.TILE_LAYOUT
        S = self.streams
        page_table = zeros((n, self.table_width), ints)
        return Step(
            x=zeros((1, 1, S * self.hidden // TILE, TILE * n)),
            embed=zeros((1, 1, TILE, self.hidden), layout=tile),
            cur_pos=zeros((n,), ints),
            # the rows' cos and sin rows, which `load_positions` writes, and their table rows
            rope=(
                zeros((1, 1, TILE, self.cfg.head_dim)),
                zeros((1, 1, TILE, self.cfg.head_dim)),
                self._replicated(
                    torch.arange(n, dtype=torch.int32).reshape(1, n),
                    dtype=ttnn.uint32,
                ),
            ),
            page_table=page_table,
            lane_table=page_table
            if rows == 1
            else zeros((lanes, self.table_width), ints),
            meta=zeros((1, 1, lanes, 8), ttnn.uint32),
            ple=zeros((1, 1, TILE, self.cfg.ple_embed_dim or 0), layout=tile),
            ple_keep=zeros((lanes, S, TILE, 2 * TILE), layout=tile),
            pick=self._replicated(
                torch.zeros(1, 1, 1, TILE, dtype=torch.int32), dtype=ttnn.uint32
            ),
            idx_rope=(zeros((1, 1, TILE, KEY_DIM)), zeros((1, 1, TILE, KEY_DIM))),
            group_rope=(zeros((1, 1, TILE, KEY_DIM)), zeros((1, 1, TILE, KEY_DIM))),
            lanes=lanes,
            rows=rows,
            blocks=self.seq_blocks,
        )

    def _write(self, t, value, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT):
        ttnn.copy_host_to_device_tensor(self._host(value, dtype, layout), t)

    def _host(self, value, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT):
        return ttnn.from_torch(
            value,
            dtype=dtype,
            layout=layout,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def ple_rows(
        self, tokens: list[int], before: tuple[int, ...] = (), lane: int = 0
    ) -> torch.Tensor:
        """The n-gram rows [R, E] of `tokens`, which follow the lane's tokens and `before`."""
        committed = self.lanes[lane].tokens
        history = ([self.cfg.eos_token_id] * 2 + committed[-2:] + list(before))[-2:]
        return self.ple_table.lookup(
            torch.tensor(tokens)[None], torch.tensor([history])
        )[0]

    def _buffer(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        """A reused BF16 host buffer: fresh allocations of this size cost page faults."""
        key = (name, shape)
        if key not in self.buffers:
            self.buffers[key] = torch.zeros(shape, dtype=torch.bfloat16)
        return self.buffers[key]

    def rope_rows(
        self, positions: list[int], dim: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The cos and sin rows of the positions as a step's [1, 1, 32, dim] tables (by default of
        the attention heads)."""
        dim = dim or self.cfg.head_dim
        if dim not in self.rope_tables:  # every position's rows, made once
            every = torch.arange(self.max_seq_len + MARGIN)
            self.rope_tables[dim] = [
                t.to(torch.bfloat16) for t in rope_rows(self.cfg, every, dim)
            ]
        at = torch.tensor(positions)
        out = []
        for table in self.rope_tables[dim]:
            rows = self._buffer(f"rope{dim}.{len(out)}", (1, 1, TILE, dim))
            rows[0, 0, : len(positions)] = table[at]
            out.append(rows)
        return out[0], out[1]

    def _ints(self, t, values, dtype=ttnn.int32):
        value = torch.tensor(values, dtype=torch.int32).reshape(tuple(t.shape))
        self._write(t, value, dtype)

    def _table(self, lane: int) -> list[int]:
        table = self.lanes[lane].table[: self.table_width]
        return table + [TRASH] * (self.table_width - len(table))

    def load_positions(self, step: Step, spans: dict[int, tuple[int, int]]):
        """Write the positions of a step whose lane b runs `spans[b]` = (first position, active
        rows): first, first + 1, ... They do not depend on the tokens, so the host writes them while
        the graph before the step runs (see `run`). The other rows are inactive: they write no cache
        and route to no expert. Inputs that already hold their values are not written again."""
        T = step.rows
        rope, pos = [], []
        for b in range(step.lanes):
            first, active = spans.get(b, (0, 0))
            assert first + active <= self.max_seq_len
            for t in range(T):
                p = min(first + t, self.max_seq_len - 1)
                rope.append(p)
                pos.append(p if t < active else -1)
        if step.written.get("pos") != pos:
            self._ints(step.cur_pos, pos)
            step.written["pos"] = pos
        if step.written.get("rope") != rope:
            for t, rows in zip(step.rope[:2], self.rope_rows(rope), strict=True):
                self._write(t, rows)
            groups = [p // GROUP * GROUP for p in rope]
            for tables, at in ((step.idx_rope, rope), (step.group_rope, groups)):
                for t, rows in zip(tables, self.rope_rows(at, KEY_DIM), strict=True):
                    self._write(t, rows)
            step.written["rope"] = rope
        tables = [self._table(b) for b in range(step.lanes)]
        if tables != step.tables:
            self._ints(step.page_table, [t for t in tables for _ in range(T)])
            if T > 1:
                self._ints(step.lane_table, tables)
            step.tables = tables

    def load_state(self, step: Step, running: set[int]):
        """Write how much of each lane's last target step continues: the lanes in `running` run
        the step, the others keep their states."""
        meta = torch.zeros(1, 1, step.lanes, 8, dtype=torch.int32)
        keeps = []
        for b in range(step.lanes):
            s = self.lanes[b]
            meta[0, 0, b, :3] = torch.tensor(
                [s.keep, max(s.last_rows, 1), b in running]
            )
            keep = s.keep if b in running else None
            keeps.append((keep, s.last_rows, s.ple_where))
        values = (meta[0, 0, :, :3].flatten().tolist(), keeps)
        if step.written.get("state") == values:
            return
        step.written["state"] = values
        self._write(step.meta, meta, ttnn.uint32)
        if self.ple_block is not None:
            value = self.ple_block.keep_host(keeps)
            self._write(step.ple_keep, value, layout=ttnn.TILE_LAYOUT)

    def load_tokens(self, step: Step, tokens: list[int], target: bool = True):
        """Write the embeddings of the step's rows: the target's input, or the drafter's."""
        assert len(tokens) == step.lanes * step.rows
        # numpy: a torch gather wakes its thread pool, which costs more than the gather
        emb = torch.from_numpy(self.embedding_rows[tokens]).view(torch.bfloat16)
        if not target:
            embed = self._buffer("embed", (1, 1, TILE, self.hidden))
            embed[0, 0, : len(tokens)] = emb
            self._write(step.embed, embed, layout=ttnn.TILE_LAYOUT)
            return
        self._write(step.x, to_row_tiles(emb.repeat(1, self.streams)))

    def load_ple(self, step: Step, ple: torch.Tensor):
        """Write the n-gram rows [L * T, E] of a target step."""
        e = self._buffer("ple", (1, 1, TILE, self.cfg.ple_embed_dim or 0))
        e[0, 0, : len(ple)] = ple
        self._write(step.ple, e, layout=ttnn.TILE_LAYOUT)

    def load_pick(self, step: Step, rows: dict[int, int]):
        """Write the drafter's pick: lane b drafts from row `rows[b]` of the step."""
        m = torch.zeros(1, 1, 1, TILE, dtype=torch.int32)
        for b, r in rows.items():
            m[..., b] = r
        self._write(step.pick, m, dtype=ttnn.uint32)

    # -- prefill -------------------------------------------------------------

    def rewind(self, lane: int = 0):
        """Uncommit the last target step's tokens of a lane: its GDN and PLE states are not folded
        in yet, so a prefill pass can run them again from the state before the step."""
        s = self.lanes[lane]
        del s.tokens[s.position - s.keep :]
        s.keep = s.last_rows = 0
        s.ple_where = TILE

    def allocate_passes(self):
        """The persistent tensors of the prefill passes (`Pass`, one per size of PREFILL_ROWS),
        the attention blocks' page tables, and the passes' own copy of the GDN and PLE states,
        which `prefill_pass` fills from the lane it runs and copies back."""
        if self.passes:
            return
        S, H, E = self.streams, self.hidden, self.cfg.ple_embed_dim or 0
        dim = self.cfg.head_dim
        rm = ttnn.ROW_MAJOR_LAYOUT

        def zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
            return self._replicated(torch.zeros(shape), layout, dtype)

        for T in PREFILL_ROWS:
            mixed = zeros((1, 1, T, H))
            self.passes[T] = Pass(
                rows=T,
                emb=zeros((1, 1, T, H), layout=rm),
                after=zeros((1, 1, T, H), layout=rm),
                mask=zeros((1, 1, T, 1)),
                tail=zeros((1, 1, TILE, T)),
                ple=zeros((1, 1, T, E)),
                ple_last=zeros(tuple(history_selector(S, T, 0).shape)),
                cos=zeros((1, 1, T, dim)),
                sin=zeros((1, 1, T, dim)),
                x=zeros((1, S, T, H)),
                w=zeros((1, S, T, 1)),
                mixed=mixed,
            )
        ints = ttnn.int32
        self.pass_tables = (
            zeros((1, self.table_width), ints, rm),
            zeros((1, self.table_width), ints, rm),
            zeros((1,), ints, rm),
        )
        self.pass_state = [
            _pass_state(layer, state)
            for layer, state in zip(self.layers, self.states[0], strict=True)
        ]

    def _pass_rows(self, buf: Pass, lane: int, first: int, n: int) -> PrefillRows:
        """Write the attention inputs of a pass of n rows from `first` in buf's T rows."""
        T, dim = buf.rows, self.cfg.head_dim
        lead = first % GRID
        block = (first - lead) // self.block_size
        if dim not in self.rope_tables:
            self.rope_rows([0])
        for t, table in zip((buf.cos, buf.sin), self.rope_tables[dim], strict=True):
            rows = table[first : first + T].reshape(1, 1, T, dim)
            self._write(t, rows, layout=ttnn.TILE_LAYOUT)
        table = self._table(lane)
        fill = table[block:] + [TRASH] * block
        page_table, fill_table, start = self.pass_tables
        self._ints(page_table, table)
        self._ints(fill_table, fill)
        self._ints(start, [first - lead])
        return PrefillRows(
            first=first,
            lead=lead,
            cos=buf.cos,
            sin=buf.sin,
            page_table=page_table,
            fill_table=fill_table,
            start=start,
            block=table[block],
            count=n,
            blocks=table,
        )

    def _write_pass(
        self, buf: Pass, lane: int, rows: list[int], after: list[int] | None
    ) -> PrefillRows:
        """Write the inputs of a pass of `rows`, the tokens of a lane from its position on, and
        with `after` the token after each row for the drafter. Inputs that hold their values
        already are not written again."""
        T, n, H = buf.rows, len(rows), self.hidden
        S = self.streams

        def embeddings(name: str, tokens: list[int]):
            out = self._buffer(name, (1, 1, T, H))
            out[0, 0, :n] = torch.from_numpy(self.embedding_rows[tokens]).view(
                torch.bfloat16
            )
            out[0, 0, n:] = 0
            return out

        self._write(buf.emb, embeddings("pass_emb", rows))
        if after is not None:
            self._write(buf.after, embeddings("pass_after", after))
        e = self._buffer("pass_ple", (1, 1, T, self.cfg.ple_embed_dim or 0))
        e[0, 0, :n] = self.ple_rows(rows, lane=lane)
        e[0, 0, n:] = 0
        self._write(buf.ple, e, layout=ttnn.TILE_LAYOUT)
        if buf.written.get("active") != n:
            mask = torch.zeros(1, 1, T, 1)
            mask[0, 0, :n] = 1.0
            tail = torch.zeros(1, 1, TILE, T)
            for i in range(3):
                tail[0, 0, i, n - 3 + i] = 1.0
            tile = ttnn.TILE_LAYOUT
            self._write(buf.mask, mask, layout=tile)
            self._write(buf.tail, tail, layout=tile)
            self._write(buf.ple_last, history_selector(S, T, n), layout=tile)
            buf.written["active"] = n
        return self._pass_rows(buf, lane, self.lanes[lane].position, n)

    def _segment(self, k: int, buf: Pass, drafts: bool):
        """Segment k of a prefill pass, which a trace can hold: the layers from the MoE half of
        attention layer k - 1 (or from the embeddings) to the mix into attention layer k, whose
        input it leaves in buf.mixed and residual in buf.x and buf.w; the last one ends with the
        drafter's block input in buf.mixed if `drafts`. Reads and writes only buf's tensors and the
        pass state."""
        layers, attention = self.layers, self.attention_at
        if k == 0:
            emb = ttnn.to_layout(buf.emb, ttnn.TILE_LAYOUT)
            x = ttnn.concat([emb] * self.streams, dim=1)
            emb.deallocate(True)
            y = w = None
            start = 0
        else:
            a = attention[k - 1]
            w1 = None if buf.w is None else ttnn.clone(buf.w)
            x, y, w = layers[a].prefill_moe(
                ttnn.clone(buf.x), ttnn.clone(buf.mixed), w1
            )
            start = a + 1
        end = attention[k] if k < len(attention) else len(layers)
        for i in range(start, end):
            x, y, w = layers[i].prefill(x, y, w, buf, self.pass_state[i])
        if k < len(attention):
            mixed, x2, w1 = layers[end].prefill_mix(x, y, w, buf, self.pass_state[end])
            ttnn.copy(mixed, buf.mixed)
            ttnn.copy(x2, buf.x)
            if w1 is not None:
                assert buf.w is not None
                ttnn.copy(w1, buf.w)
            _free(mixed, x2, w1)
            return
        if drafts:
            assert self.drafter is not None
            yw = ttnn.multiply(y, w)
            streams = ttnn.add(x, yw)
            yw.deallocate(True)
            embed = ttnn.to_layout(buf.after, ttnn.TILE_LAYOUT)
            mixed = self.drafter.prefill_mix(streams, embed)
            embed.deallocate(True)
            ttnn.copy(mixed, buf.mixed)
            mixed.deallocate(True)
        _free(x, y, w)

    def _attend(self, k: int, buf: Pass, rows: PrefillRows, lane: int):
        """The attention block of attention layer k of a pass, outside the traces: its input and
        output are buf.mixed."""
        i = self.attention_at[k]
        attention = self.layers[i].self_attn
        assert attention is not None
        out = attention.prefill(buf.mixed, self.kv[i], rows, self.states[lane][i][0])
        ttnn.copy(out, buf.mixed)
        out.deallocate(True)

    def _copy_state(self, src: list, dst: list):
        for a, b in zip(src, dst, strict=True):
            for t, u in zip(a, b, strict=True):
                ttnn.copy(t, u)

    def prefill_pass(
        self, rows: list[int], after: list[int] | None = None, lane: int = 0
    ):
        """Commit `rows`, the tokens of a lane from its position on, in one pass of T rows; needs
        `keep` 0 (see `rewind`). With `after`, the token after each row, the drafter's KV cache
        covers the rows too.

        The pass runs its segments (`_segment`) as traces once `capture_passes` captured them,
        and the attention blocks between them, whose shapes depend on the position, as ops. The
        segments run on the pass state, which holds a copy of the lane's GDN and PLE states."""
        s = self.lanes[lane]
        assert s.keep == 0
        first, n = s.position, len(rows)
        T = next(t for t in PREFILL_ROWS if t >= n)
        assert first + T <= self.max_seq_len + MARGIN - GRID
        buf = self.passes[T]
        drafts = after is not None and self.drafter is not None
        if drafts:
            assert after is not None
            assert len(after) == n
        attention = self._write_pass(buf, lane, rows, after if drafts else None)
        mine = [
            _pass_tensors(*ls)
            for ls in zip(self.layers, self.states[lane], strict=True)
        ]
        ours = [
            _pass_tensors(*ls) for ls in zip(self.layers, self.pass_state, strict=True)
        ]
        self._copy_state(mine, ours)
        self.place.split_grid(False)
        traced = bool(buf.traces) and drafts == (self.drafter is not None)
        for k in range(len(self.attention_at) + 1):
            if traced:
                ttnn.execute_trace(self.mesh, buf.traces[k], cq_id=0, blocking=False)
            else:
                self._segment(k, buf, drafts)
            if k < len(self.attention_at):
                self._attend(k, buf, attention, lane)
        if drafts:
            assert self.drafter is not None
            fill = self.drafter.layer.self_attn
            assert fill is not None
            fill.fill(buf.mixed, self.draft_kv, attention, self.drafter.rings[lane])
        self._copy_state(ours, mine)
        s.tokens += rows

    def capture_passes(self):
        """Capture the segments of a pass of every size as traces, each after a run of the pass
        that compiles its programs. A pass's traces write intermediates wherever the allocator put
        them at the capture, so the capture comes after every other persistent tensor."""
        drafts = self.drafter is not None
        for T, buf in self.passes.items():
            if self.max_seq_len < T:
                continue
            self.reset(0)
            rows = [0] * T
            self.prefill_pass(rows, rows if drafts else None)
            self.reset(0)
            attention = self._write_pass(buf, 0, rows, rows if drafts else None)
            traces = []
            for k in range(len(self.attention_at) + 1):
                trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                self._segment(k, buf, drafts)
                ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
                traces.append(trace)
                if k < len(self.attention_at):
                    self._attend(k, buf, attention, 0)
            buf.traces = traces
        self.reset(0)
        ttnn.synchronize_device(self.mesh)

    def _layers(self, first: int, end: int, step: Step, x, y=None, w=None):
        lanes = self.states[: step.lanes]
        for i in range(first, end):
            states = [s[i] for s in lanes]
            x, y, w = self.layers[i].decode(x, y, w, step, states, self.kv[i])
        return x, y, w

    def forward_embed(self, step: Step):
        """The layers before the PLE layer, on the whole grid: returns the next (x, y, w)."""
        # the layers free their inputs; the step's input stays for the next run of a trace
        x = ttnn.clone(step.x, memory_config=ttnn.L1_MEMORY_CONFIG)
        return self._layers(0, self.ple_at, step, x)

    def forward_head(self, step: Step, x, y, w):
        """The layers from the PLE layer to `split`, on the whole grid."""
        return self._layers(self.ple_at, self.split, step, x, y, w)

    def forward_tail(self, step: Step, x, y, w, logits=False):
        """The other layers and the head, on the split grid next to the prefetcher."""
        rows = step.lanes * step.rows
        self.prefetcher.start(RING_SLOTS if rows <= 8 else WIDE_RING_SLOTS)
        x, y, w = self._layers(self.split, len(self.layers), step, x, y, w)
        self.prefetcher.stop()
        mixed, streams, _ = self.ops.hyper(x, self.final_hyper, y, w)
        _free(x, y, w)
        # the drafter's steps keep a DRAM copy of the final mix, so that a lane the host verifies
        # gets its logits; one in L1 per graph would crowd the hub
        final = None
        if self.drafter is not None and not logits:
            final = row_tiles(
                self.mesh, mixed.shape[2], rows, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            copy_pages(self.place, mixed, final)
        return streams, self._head(mixed, rows, logits), final

    def _head(self, mixed, rows: int, logits: bool) -> ttnn.Tensor:
        """The lists of every row's largest logits (`Head.candidates`), or with `logits` the
        logits buffer."""
        if not logits:
            assert self.head.top is not None
            lists = self.head.top(mixed, self.head.weight)
            mixed.deallocate(True)
            return lists
        if rows not in self.logit_buffers:
            self.logit_buffers[rows] = self.head.program.allocate_logits(rows)
        buffer = self.logit_buffers[rows]
        best = self.head.program(mixed, self.head.weight, buffer)
        mixed.deallocate(True)
        best.deallocate(True)
        return buffer

    def _full_logits(self, final, rows: int) -> torch.Tensor:
        """The logits [rows, vocab] of a step's kept final mix, by the head that writes them."""
        buffer = self.logit_buffers[rows]
        mixed = self.place.row_tiles(final.shape[2], rows)
        copy_pages(self.place, final, mixed)
        best = self.head.program(mixed, self.head.weight, buffer)
        mixed.deallocate(True)
        best.deallocate(True)
        return self.host_logits(buffer, rows)

    def greedy(self, best, rows: int) -> list[int]:
        """The most likely token of every row from the draft head's best pairs of both chips."""
        return self.head.winners(best, rows).tolist()

    def host_logits(self, buffer, rows: int) -> torch.Tensor:
        out = ttnn.to_torch(
            buffer, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1)
        )
        return out.reshape(rows, -1).float()

    def accept(self, lane: int, tokens: list[int], keep: int, rows: int):
        """Account for a target step of `tokens` of a lane, of `rows` rows per lane, of which the
        first `keep` continue the sequence."""
        s = self.lanes[lane]
        s.tokens += tokens[:keep]
        s.keep, s.last_rows, s.ple_where = keep, rows, TILE

    def draft_graph(self, streams, step: Step):
        """The drafter's device graph on the rows of the target streams, or with `streams` None on
        the lanes' last drafts."""
        assert self.drafter is not None
        assert self.draft_head is not None
        mixed = self.drafter.forward(streams, step, self.draft_kv, streams is not None)
        assert self.draft_head.top is not None
        lists = self.draft_head.top(mixed, self.draft_head.weight)
        mixed.deallocate(True)
        return lists

    # -- traces --------------------------------------------------------------

    def configs(self, target=STEP_ROWS, depth: int = 0) -> list[tuple[int, int]]:
        """The (lanes, rows) of the target steps: one lane of any of `target` rows, and every
        lane count of `LANE_COUNTS` up to the model's lanes with `depth` + 1 rows per lane."""
        out = {(1, r) for r in target}
        for lanes in LANE_COUNTS[1:]:
            if lanes <= len(self.lanes) and lanes * (depth + 1) <= TILE:
                out.add((lanes, depth + 1))
        return sorted(out)

    def prepare(
        self,
        target=STEP_ROWS,
        depth: int = 0,
        write_logits: bool = False,
        snapshots: int = 0,
    ):
        """Allocate the step inputs, compile the graphs and capture them as traces: the target
        steps of `configs`, writing the best pairs or with `write_logits` the logits, and with
        `depth` drafts the drafter's graphs for `run`. Allocations after a capture could take the
        addresses of the traces' intermediates, so every persistent tensor comes first."""
        mesh = self.mesh
        self.write_logits = write_logits
        self.depth = depth
        configs = self.configs(target, depth)
        if depth:
            assert self.drafter is not None
        self.steps = {c: self.new_step(*c) for c in configs}
        self.draft_steps = self._draft_steps(configs, depth)
        self.allocate_snapshots(snapshots)
        self._allocate_indexer_inputs()
        for step in self.steps.values():  # valid inputs to compile with
            self.load_step(step)
        for step in self.draft_steps.values():
            self.load_step(step, target=False)
        for lanes, rows in configs:
            n = lanes * rows
            self.logit_buffers.setdefault(n, self.head.program.allocate_logits(n))
            if self.ple_block is not None:
                self.ple_block._taps(rows, lanes)  # noqa: SLF001 - its constant inputs

        def capture(key, run):
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            out = run()
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
            self.traces[key] = (trace, out)
            return out

        place = self.place
        streams = {}
        attention = self.ops.attention
        for sparse in self.variants():
            attention.sparse = sparse
            for c in configs:
                step = self.steps[c]
                head = self.forward_head(step, *self.forward_embed(step))  # compiles
                place.split_grid(True)
                streams_out, head_out, final = self.forward_tail(
                    step, *head, logits=write_logits
                )
                streams_out.deallocate(True)
                if not write_logits:
                    head_out.deallocate(True)
                if final is not None:  # compiles the head that writes the logits
                    self._full_logits(final, c[0] * c[1])
                    final.deallocate(True)
                place.split_grid(False)
                # A graph frees the outputs of the one before, whose addresses later graphs may
                # take. Only the next graph reads them, right after.
                embed = capture(
                    ("embed", *c, sparse), partial(self.forward_embed, step)
                )
                head = capture(
                    ("head", *c, sparse), partial(self.forward_head, step, *embed)
                )
                place.split_grid(True)
                tail = capture(
                    ("target", *c, sparse),
                    partial(self.forward_tail, step, *head, logits=write_logits),
                )
                place.split_grid(False)
                streams[c] = tail[0]
            for key, step in sorted(self.draft_steps.items()):
                source = streams[key] if len(key) == 2 else None
                run = partial(self.draft_graph, source, step)
                first = run()  # compiles the programs
                first.deallocate(True)
                capture(("draft", *key, sparse), run)
        attention.sparse = False
        for b in range(len(self.lanes)):
            self.reset(b)

    def load_step(self, step: Step, target: bool = True):
        """Valid inputs: every lane runs from position 0."""
        n = step.lanes * step.rows
        spans = dict.fromkeys(range(step.lanes), (0, step.rows))
        self.load_positions(step, spans)
        if target:
            self.load_state(step, set(spans))
            self.load_ple(step, self.ple_rows([0] * n))
        self.load_tokens(step, [0] * n, target)

    def compile_prefill(self):
        """Run a prefill pass of every size once, so that a request does not wait for the programs.
        A pass's attention grid holds T rows plus up to 63 earlier ones, in three sizes."""
        for rows in PREFILL_ROWS:
            for lead in (0, TILE // 2, TILE + TILE // 2):
                self.reset(0)
                self.lanes[0].tokens = [0] * lead
                self.prefill_pass([0] * rows, [0] * rows if self.drafter else None)
        self.reset(0)
        if len(self.variants()) > 1:
            self._compile_sparse_prefill()
        ttnn.synchronize_device(self.mesh)

    def _compile_sparse_prefill(self):
        """Run one attention layer's sparse prefill at every pass size: the other layers share its
        programs. It writes junk K and V to lane 0's blocks, which a reset drops."""
        i = self.attention_at[0]
        attention = self.layers[i].self_attn
        assert attention is not None
        for rows in PREFILL_ROWS:
            first = DENSE_TOKENS + 1 - rows // 2
            if first + rows > self.max_seq_len + MARGIN - GRID:
                continue
            buf = self.passes[rows]
            out = attention.prefill(
                buf.mixed,
                self.kv[i],
                self._pass_rows(buf, 0, first, rows),
                self.states[0][i][0],
            )
            out.deallocate(True)
        self.reset(0)

    def _draft_steps(self, configs, depth: int) -> dict:
        """The drafter's steps: one per target step, and with chains one row per lane."""
        if not depth:
            return {}
        steps = {c: self.new_step(*c) for c in configs}
        if depth > 1:
            for lanes in {c[0] for c in configs}:
                steps[lanes,] = self.new_step(lanes, 1)
        return steps

    def _allocate_indexer_inputs(self):
        """The indexer's constant and shared inputs of every step and of the sparse prefill."""
        attention = self.ops.attention
        for step in [*self.steps.values(), *self.draft_steps.values()]:
            attention.head_sums(step.lanes * step.rows)
            attention.index_queries(step.lanes * step.rows)

    def variants(self) -> list[bool]:
        """The graphs of a step: dense attention, and for longer contexts the indexer's selection."""
        return [False] + ([True] if self.max_seq_len > DENSE_TOKENS else [])

    def _dram_free(self) -> int:
        view = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
        return view.largest_contiguous_bytes_free_per_bank * view.num_banks

    def release_traces(self):
        for trace, _ in self.traces.values():
            ttnn.release_trace(self.mesh, trace)
        self.traces.clear()

    def launch(self, key):
        """Start the trace of a graph of `prepare`: returns its output."""
        trace, out = self.traces[key]
        ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
        return out

    def launch_target(self, config: tuple[int, int], ple=None, sparse: bool = False):
        """Start a target step: returns its (streams, lists, final mix). ple: a function that writes the
        n-gram rows, which runs while the layers before the PLE layer run. sparse: the graphs that
        select the tokens of long contexts."""
        self.launch(("embed", *config, sparse))
        if ple is not None:
            ple()
        self.launch(("head", *config, sparse))
        self.place.split_grid(True)
        out = self.launch(("target", *config, sparse))
        self.place.split_grid(False)
        return out

    # -- generation ----------------------------------------------------------

    def config(self, lanes: int, rows: int) -> tuple[int, int]:
        """The smallest step of `prepare` with lanes 0 .. lanes - 1 and `rows` rows each."""
        return min(
            (c for c in self.steps if c[0] >= lanes and c[1] >= rows),
            key=lambda c: (c[0] * c[1], c[1]),
        )

    def widths(self, lane: int) -> list[int]:
        """The rows per lane of the steps that run `lane`."""
        lanes = min(c[0] for c in self.steps if c[0] > lane)
        return sorted(c[1] for c in self.steps if c[0] == lanes)

    def logits(self, lane: int = 0) -> torch.Tensor:
        """The logits of a lane's rows of the last `run`, with `write_logits`."""
        assert self.pending is not None
        buffer, n, spans = self.pending
        if not isinstance(buffer, torch.Tensor):  # read every lane's rows once
            buffer = self.host_logits(buffer, n)
            self.pending = (buffer, n, spans)
        first, rows = spans[lane]
        return buffer[first : first + rows]

    def run(
        self,
        entries: dict[int, Entry],
        depth: int = 0,
        host: frozenset[int] = frozenset(),
    ) -> dict[int, tuple[list[int], list[int]]]:
        """Run one target step of the lanes of `entries`, and commit each lane's rows up to its
        first wrong draft when it verifies drafts.

        Returns per lane (the target's next token after each kept row, the drafts of the tokens
        after them), or nothing with `write_logits` (see `logits`). With `depth`, the drafter reads
        the kept rows and the token after each: the next row, then `next_token` or the target's own
        token, and lanes without `next_token` chain drafts up to `depth`.

        When every lane knows its `next_token`, the step returns nothing and reads nothing back:
        the host goes on to the next step while the device runs this one."""
        lanes = 1 + max(entries)
        config = self.config(lanes, max(len(e.tokens) for e in entries.values()))
        L, T = config
        step = self.steps[config]
        spans = {b: (self.lanes[b].position, len(e.tokens)) for b, e in entries.items()}
        rows = []
        for b in range(L):
            e = entries.get(b)
            tokens = e.tokens if e is not None else [0]
            rows += tokens + tokens[-1:] * (T - len(tokens))  # inactive rows
        self.load_positions(step, spans)
        self.load_state(step, set(entries))
        self.load_tokens(step, rows)
        # the graphs that select tokens, if a row or a draft after it attends beyond DENSE_TOKENS
        last = max(self.lanes[b].position + len(e.tokens) for b, e in entries.items())
        self.sparse = last + depth >= DENSE_TOKENS and len(self.variants()) > 1

        def ple():  # while the layers before the PLE layer run
            parts = []
            for b in range(L):
                e = entries.get(b)
                lane_rows = rows[b * T : (b + 1) * T]
                parts.append(
                    self.ple_rows(lane_rows, lane=b)
                    if e is not None
                    else torch.zeros(T, self.cfg.ple_embed_dim or 0)
                )
            self.load_ple(step, torch.cat(parts))

        _, out, final = self.launch_target(config, ple, self.sparse)
        for b in range(L):
            if b not in entries:  # see `keep_matrix`
                self.lanes[b].ple_where = PARKED
        if self.write_logits:
            for b, e in entries.items():
                self.accept(b, e.tokens, len(e.tokens), T)
            self.pending = (
                out,
                L * T,
                {b: (b * T, len(e.tokens)) for b, e in entries.items()},
            )
            return {}
        firsts = {b: self.lanes[b].position for b in entries}
        held = {b: e for b, e in entries.items() if b in host and e.next_token is None}
        if held:
            self._hold(held, config, firsts, final)
            entries = {b: e for b, e in entries.items() if b not in held}
            if not entries:
                return {}
        # while the target runs: the drafter's positions, if it keeps every row
        if depth:
            self.load_positions(
                self.draft_steps[config],
                {b: (firsts[b], len(e.tokens)) for b, e in entries.items()},
            )
        if all(e.next_token is not None for e in entries.values()):
            self._commit_known(entries, config, firsts, depth)
            return {}
        result, after = self._pick(entries, out, firsts, config)
        if depth:
            for b, drafts in self._drafts(
                entries, config, firsts, after, depth
            ).items():
                result[b] = (result[b][0], drafts)
        return result

    def _commit_known(self, entries: dict[int, Entry], config, firsts, depth: int):
        """Commit the rows of lanes that all know their next token, and run the drafter on them
        only for its KV cache."""
        for b, e in entries.items():
            assert not e.verify
            self.accept(b, e.tokens, len(e.tokens), config[1])
        if depth:
            after = {b: [*e.tokens[1:], e.next_token or 0] for b, e in entries.items()}
            self._draft(config, firsts, after)

    def _hold(self, held: dict[int, Entry], config, firsts: dict[int, int], final):
        """Keep the lanes the host verifies for `finish`, with the logits of their rows: every
        row of a verifying lane, the last one of a prompt."""
        assert self.held is None
        L, T = config
        logits = self._full_logits(final, L * T)
        self.host_rows = {
            b: logits[
                b * T + (0 if e.verify else len(e.tokens) - 1) : b * T + len(e.tokens)
            ]
            for b, e in held.items()
        }
        self.held = (held, config, {b: firsts[b] for b in held})

    def finish(self, picked: dict[int, list[int]], depth: int) -> dict[int, list[int]]:
        """Commit the tokens the host picked for the lanes of the last `run` it verifies: a
        verifying lane's accepted drafts and next token, a prompt's next token. Returns their next
        drafts, the drafter's argmax: the host verifies them as a deterministic proposal."""
        assert self.held is not None
        held, config, firsts = self.held
        self.held = None
        self.host_rows = {}
        T = config[1]
        after = {}
        for b, e in held.items():
            tokens = picked[b]
            keep = len(tokens) if e.verify else len(e.tokens)
            self.accept(b, e.tokens, keep, T)
            after[b] = e.tokens[1:keep] + tokens[-1:]
        if not depth:
            return {b: [] for b in held}
        greedy = {b: replace(e, sampling=None) for b, e in held.items()}
        return self._drafts(greedy, config, firsts, after, depth)

    def _drafts(
        self,
        entries: dict[int, Entry],
        config: tuple[int, int],
        firsts: dict[int, int],
        after: dict[int, list[int]],
        depth: int,
    ) -> dict[int, list[int]]:
        """The drafts after the kept rows of the lanes that sample: the drafter on the rows
        (`_draft`), then chained drafts. While the first draft runs, the host writes the inputs of
        the next graph."""
        L = config[0]
        lists = self._draft(config, firsts, after)
        samplings = {
            b: e.sampling or GREEDY for b, e in entries.items() if e.next_token is None
        }
        for b in samplings:
            self.proposals[b] = []
        goals = {b: self._goal(b, depth) for b in samplings}
        follow = len(samplings) == len(entries)
        if depth > 1:
            self._chain_positions(L, dict.fromkeys(samplings, 0), goals)
        elif follow:
            self._next_target(goals)
        first = self._propose(lists, L, {b: b for b in samplings}, samplings)
        drafting = {b: [t] for b, t in first.items()}
        return self.chain(drafting, depth, L, samplings, follow)

    def _goal(self, lane: int, depth: int) -> int:
        """The drafts a lane makes after its last kept row: `depth`, or its room left."""
        return min(depth, self.max_seq_len - self.lanes[lane].position)

    def _chain_positions(
        self, lanes: int, made: dict[int, int], goals: dict[int, int]
    ) -> bool:
        """Write the positions of the chained draft after each lane's `made` drafts. Returns
        whether a lane chains on."""
        spans = {
            b: (self.lanes[b].position + n, 1)
            for b, n in made.items()
            if n + 1 < goals[b]
        }
        if spans:
            self.load_positions(self.draft_steps[lanes,], spans)
        return bool(spans)

    def _next_target(self, goals: dict[int, int]):
        """Write the positions and states of the target step that most likely comes next, while
        the drafter runs: each lane verifies its drafts from its position."""
        rows = {b: 1 + max(1, g) for b, g in goals.items()}
        lanes, width = 1 + max(rows), max(rows.values())
        if not any(c[0] >= lanes and c[1] >= width for c in self.steps):
            return
        step = self.steps[self.config(lanes, width)]
        self.load_positions(
            step, {b: (self.lanes[b].position, r) for b, r in rows.items()}
        )
        self.load_state(step, set(rows))

    def _propose(
        self, lists, rows: int, picks: dict[int, int], samplings: dict[int, Sampling]
    ) -> dict[int, int]:
        """The next draft of each lane from row `picks[b]` of the draft head's lists of `rows`
        rows: the argmax, or drawn from the drafter's distribution, whose proposal joins the
        lane's `proposals`."""
        values, tokens = self.draft_head.candidates(lists, rows)  # pyrefly: ignore
        out = {}
        for b, row in picks.items():
            s = samplings[b]
            have = self.proposals.setdefault(b, [])
            if s.greedy:
                token, q = int(tokens[row, 0]), None
            else:
                position = self.lanes[b].position + 1 + len(have)
                token, q = sampling.draw(values[row], tokens[row], s, position)
            have.append((token, q))
            out[b] = token
        return out

    def _pick(self, entries: dict[int, Entry], out, firsts: dict[int, int], config):
        """Pick each lane's tokens from the candidates of a target step of `config` and commit
        its kept rows. Returns per lane (the picked tokens, no drafts) and the token
        after each kept row, which the drafter reads."""
        lanes, rows = config
        values, tokens = self.head.candidates(out, lanes * rows)
        result, after = {}, {}
        for b, e in entries.items():
            n = len(e.tokens)
            # a verifying lane checks every row; otherwise only the last row picks a token
            first = b * rows + (0 if e.verify else n - 1)
            drafts = e.tokens[1:] if e.verify else []
            made = self.proposals.pop(b, [])
            proposals = [
                made[i][1] if i < len(made) and made[i][0] == d else None
                for i, d in enumerate(drafts)
            ]
            picked = sampling.verify(
                values[first : b * rows + n],
                tokens[first : b * rows + n],
                drafts,
                e.sampling or GREEDY,
                firsts[b] + first - b * rows + 1,
                proposals,
            )
            keep = len(picked) if e.verify else n
            self.accept(b, e.tokens, keep, rows)
            nxt = e.next_token if e.next_token is not None else picked[-1]
            after[b] = e.tokens[1:keep] + [nxt]
            result[b] = (picked if e.verify else picked[-1:], [])
        return result, after

    def _draft(self, config, firsts: dict[int, int], after: dict[int, list[int]]):
        """Launch the drafter on the kept rows of the last target step: lane b's rows from
        `firsts[b]`, `after[b]` the token after each. Returns its best pairs."""
        L, T = config
        step = self.draft_steps[config]
        spans = {b: (firsts[b], len(t)) for b, t in after.items()}
        tokens = []
        for b in range(L):
            t = after.get(b, [0])
            tokens += t + t[-1:] * (T - len(t))  # inactive rows
        self.load_positions(step, spans)
        self.load_tokens(step, tokens, target=False)
        self.load_pick(step, {b: b * T + len(t) - 1 for b, t in after.items()})
        return self.launch(("draft", *config, self.sparse))

    def chain(
        self,
        drafts: dict[int, list[int]],
        depth: int,
        lanes: int,
        samplings: dict[int, Sampling] | None = None,
        follow: bool = False,
    ) -> dict[int, list[int]]:
        """Extend each lane's drafts of the token at its position by drafts from the last one, up to
        `depth` or the end of the lane's room, picked as `_propose` does. While a draft runs, the
        host writes the positions of the next one, and after the last one with `follow` those of
        the next target step (`_next_target`): the command queue runs the writes after the
        graph."""
        samplings = samplings or dict.fromkeys(drafts, GREEDY)
        step = self.draft_steps.get((lanes,))
        goal = {b: self._goal(b, depth) for b in drafts}
        while True:
            live = [b for b, d in drafts.items() if len(d) < goal[b]]
            if not live:
                return drafts
            assert step is not None
            spans = {b: (self.lanes[b].position + len(drafts[b]) - 1, 1) for b in live}
            self.load_positions(step, spans)
            tokens = [drafts[b][-1] if b in spans else 0 for b in range(lanes)]
            self.load_tokens(step, tokens, target=False)
            lists = self.launch(("draft", lanes, self.sparse))
            made = {b: len(drafts[b]) for b in live}
            if not self._chain_positions(lanes, made, goal) and follow:
                self._next_target(goal)
            got = self._propose(lists, lanes, {b: b for b in live}, samplings)
            for b in live:
                drafts[b].append(got[b])

    def advance(
        self,
        rows: list[int],
        *,
        verify: bool = False,
        next_token: int | None = None,
        depth: int = 0,
        lane: int = 0,
    ):
        """`run` of one lane: returns its (tokens, drafts), or empty lists when `run` returns
        nothing."""
        out = self.run({lane: Entry(rows, verify, next_token)}, depth)
        return out.get(lane, ([], []))

    def prefill(self, tokens: list[int], stop: int, depth: int = 0, lane: int = 0):
        """Commit the known `tokens` of a lane from its position to `stop`: prefill passes for all
        but the last token of a long span, then the largest steps. With `depth`, the drafter reads
        them too, and drafts `depth` tokens after `stop` if it is the end of `tokens`. Returns the
        last `advance` result."""
        assert stop <= len(tokens)
        s = self.lanes[lane]
        if stop - s.position > PREFILL_MIN:
            self.rewind(lane)  # the pass runs the last step's rows again
        while stop - 1 - s.position >= PREFILL_MIN:
            first = s.position
            end = min(stop - 1, first + PREFILL_ROWS[-1])
            after = tokens[first + 1 : end + 1] if depth else None
            self.prefill_pass(tokens[first:end], after, lane)
        out = None
        widths = self.widths(lane)
        while s.position < stop:
            first = s.position
            end = first + max(
                [r for r in widths if first + r <= stop] or [stop - first]
            )
            known = end < len(tokens)
            out = self.advance(
                tokens[first:end],
                next_token=tokens[end] if known else None,
                depth=min(depth, 1) if known else depth,
                lane=lane,
            )
        return out

    def generate(
        self, prompt: list[int], count: int, depth: int = 0, fresh: bool = True
    ):
        """Greedy decode of `count` tokens after `prompt` in lane 0 with `depth` drafts per step,
        on the traces of `prepare`; without `fresh`, from the committed tokens, which start
        `prompt`. Returns (tokens, target steps of the decode, decode seconds)."""
        if fresh:
            self.reset(0)
        assert prompt[: self.position] == self.tokens
        result = self.prefill(prompt, len(prompt), depth)
        assert result is not None
        got, drafts = result
        out = [got[-1]]
        steps = 0
        t0 = time.perf_counter()
        while len(out) < count:
            got, drafts = self.advance([out[-1], *drafts], verify=True, depth=depth)
            out += got
            steps += 1
        return out[:count], steps, time.perf_counter() - t0

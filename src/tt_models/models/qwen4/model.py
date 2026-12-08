"""Qwen4 decode on the device: one sequence, steps of 1 to 8 tokens, with MTP drafts.

The host looks up the step's token embeddings and n-gram rows, so a step starts from the
embeddings repeated over the residual streams and runs the 40 decoder layers. Each layer mixes the
streams into the block input (`HyperMix`), runs the GDN or QSA block, mixes again with the block
output injected, and runs the MoE block, whose output the next mix injects. The final mixer feeds
the LM head. The residual streams stay replicated on both chips; the blocks split their heads and
experts over the chips and exchange partial sums. Layer 1 also adds the PLE block's n-gram features.

The MTP layer (`Drafter`) drafts the token after the next from the target's residual streams and the
next token, and further tokens from its own residual streams and its last draft. A target step
verifies the last token and its drafts as rows; the next step keeps the rows of the recurrent
states up to the first wrong draft (see `Step.meta`).

The device holds the state of one sequence: attention caches at absolute positions, GDN and PLE
histories. `snapshot` copies the recurrent part into buffers that `prepare` allocates, and
`restore` brings it back while the attention caches still hold the snapshot's tokens (`written`).
"""

import ctypes
import json
import os
import time
import warnings
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import ttnn
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from tt_models.models.gemma4.common import HIFI3, TILE, WeightLoader
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.gemma4.ops.prefetch import Item, Prefetcher
from tt_models.models.qwen4.attention import (
    GRID,
    Attention,
    AttentionOps,
    PrefillRows,
    rope_tables,
)
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.head import Head
from tt_models.models.qwen4.linear_attention import (
    LinearAttention,
    LinearAttentionOps,
    fetched,
)
from tt_models.models.qwen4.moe import Moe, MoeOps
from tt_models.models.qwen4.ops.gdn import GdnCache
from tt_models.models.qwen4.ops.hyper import HyperMix, HyperWeights, to_row_tiles
from tt_models.models.qwen4.ple import HostPLE
from tt_models.models.qwen4.ple_block import PleBlock, from_streams, to_streams

PREFIX = "model.language_model."
STEP_ROWS = (1, 2, 4, 8)  # tokens per step: the tile heights
HIFI4 = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False
)  # exact 0/1 matmuls


def step_rows(tokens: int) -> int:
    """The rows of the smallest step that holds `tokens`."""
    return next(r for r in STEP_ROWS if r >= tokens)


# DRAM per chip that snapshot buffers leave for the step inputs, the graphs' intermediates and
# a prefill pass (up to 121 MiB at 1024 rows), with room for fragmentation
SPARE_DRAM = 350 * 2**20
# the rows of a prefill pass, padded to the next of these
PREFILL_ROWS = (128, 256, 512, 1024)
PREFILL_MIN = 32  # rows below which decode steps beat a prefill pass
# positions past the sequence that a pass's padding may write
MARGIN = GRID + max(PREFILL_ROWS)
DRAFT_VOCAB = 65536  # drafts from more ids are not accepted more often


@dataclass
class Step:
    """The device inputs of a step of R consecutive tokens of the sequence."""

    x: ttnn.Tensor  # the token embeddings, repeated over the streams, as `row_tiles`
    embed: ttnn.Tensor  # the token embeddings as [1, 1, 32, H] tiles (for the drafter)
    cur_pos: ttnn.Tensor  # int32 [R]
    rope: tuple  # (cos table, sin table, uint32 [1, R] rows)
    page_table: ttnn.Tensor  # int32 [R, width], the same row for every token
    update_pos: list[ttnn.Tensor] | None  # per row: int32 [R], only that row active
    meta: ttnn.Tensor  # GDN: how much of the last step continues
    ple: ttnn.Tensor  # [1, 1, 32, E] n-gram embedding rows
    ple_keep: ttnn.Tensor  # PLE: the rows of the last step that continue (`keep_host`)
    rows: int
    loaded: bool = False  # whether the page table holds the sequence's pages


@dataclass
class Snapshot:
    """A sequence state saved on the device: see `Qwen4TT.snapshot`."""

    slot: int
    tokens: list[int]
    keep: int
    last_rows: int


@dataclass
class Prefill:
    """The device inputs of a prefill pass of T rows, the tokens from a position on."""

    active: int  # rows that hold tokens; the others pad T to a bucket
    mask: ttnn.Tensor  # [1, 1, T, 1]: 1 on the active rows
    tail: (
        ttnn.Tensor
    )  # [1, 1, 32, T]: row i < 3 picks the i-th of the last three active rows
    ple: ttnn.Tensor  # [1, 1, T, E] n-gram rows
    rows: PrefillRows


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

    def new_state(self, mesh, blocks: int, block_size: int) -> list:
        """The GdnCache, or the (k, v) caches; then the PLE state if any."""
        if self.linear_attn is not None:
            state = [self.linear_attn.cache()]
        else:
            ops = self.ops.attention
            shape = (blocks, ops.n_kv, block_size, ops.dim)
            state = [
                tuple(
                    ttnn.zeros(
                        shape,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    for _ in range(2)
                )
            ]
        if self.ple is not None:
            state.append(self.ple.history())
        return state

    def decode(self, x, y, w, step: Step, state):
        """x: the residual streams, y and w: the last MoE output and its injection weights (or None).
        Returns the next (x, y, w); frees the inputs."""
        hyper = self.ops.hyper
        if self.ple is not None:
            if y is not None:  # inject y first: the PLE gates on the whole residual
                mixed, x2, _ = hyper(x, self.attn_hyper, y, w)
                mixed.deallocate(True)
                _free(x, y, w)
                x, y, w = x2, None, None
            x2 = self.ple(x, step.ple, state[-1], step.ple_keep)
            x.deallocate(True)
            x = x2
        fetch = fetched(self.prefetcher, self.attn_item)
        mixed, x2, w1 = hyper(x, self.attn_hyper, y, w, **fetch)
        if x2 is not x:
            _free(x, y, w)
        if self.linear_attn is not None:
            out = self.linear_attn.decode(mixed, state[0], step.meta)
        else:
            assert self.self_attn is not None
            k_cache, v_cache = state[0]
            out = self.self_attn.decode(
                mixed,
                step.rope,
                k_cache,
                v_cache,
                step.page_table,
                step.cur_pos,
                step.update_pos,
            )
        mixed.deallocate(True)
        fetch = fetched(self.prefetcher, self.mlp_item)
        mixed, x3, w2 = hyper(x2, self.mlp_hyper, out, w1, **fetch)
        _free(x2, out, w1)
        y = self.moe.decode(mixed, step.cur_pos)
        mixed.deallocate(True)
        return x3, y, w2

    def prefill(self, x, y, w, batch: Prefill, state):
        """`decode` of a prefill pass: x [1, S, T, H], y [1, 1, T, H], w [1, S, T, 1]."""
        hyper = self.ops.hyper
        if self.ple is not None:
            if y is not None:  # inject y first: the PLE gates on the whole residual
                mixed, x, _ = hyper.prefill(x, self.attn_hyper, y, w)
                _free(mixed, y, w)
                y = w = None
            x2 = self.ple.prefill(x, batch.ple, state[-1], batch.active)
            x.deallocate(True)
            x = x2
        mixed, x2, w1 = hyper.prefill(x, self.attn_hyper, y, w)
        _free(y, w)
        if self.linear_attn is not None:
            out = self.linear_attn.prefill(mixed, state[0], batch.mask, batch.tail)
        else:
            assert self.self_attn is not None
            k_cache, v_cache = state[0]
            out = self.self_attn.prefill(mixed, k_cache, v_cache, batch.rows)
        mixed.deallocate(True)
        mixed, x3, w2 = hyper.prefill(x2, self.mlp_hyper, out, w1)
        _free(out, w1)
        y = self.moe.prefill(mixed)
        mixed.deallocate(True)
        return x3, y, w2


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


class Drafter:
    """The MTP layer: from the target's residual streams at position p and the embedding of the
    token at p + 1, the block input of a decoder layer of its own, whose final mix the shared LM
    head turns into the draft of the token at p + 2.

        x_s = fc_hidden(norm_hidden(streams)_s) + fc_embedding(norm_embedding(embedding))
    """

    def __init__(self, loader, weights: Weights, cfg, ops: Ops):
        self.ops = ops
        self.mesh = loader.mesh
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

        def put(t):
            return ttnn.from_torch(
                t,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        # The residual streams of the last draft, in row 0: the input of the next one.
        self.h = put(torch.zeros(1, S, TILE, H))
        # 0/1 matrices that move row r to row 0
        self.pick = {}
        for r in range(1, TILE):
            m = torch.zeros(1, S, TILE, TILE)
            m[:, :, 0, r] = 1.0
            self.pick[r] = put(m)

    def forward(self, streams, step: Step, state, keep_rows: int, last: int = 0):
        """streams: the target's residual `row_tiles` of R rows, of which the first `keep_rows`
        continue, or None to chain from the last draft (`h`); step: the drafter's step of those
        rows, with the next tokens' embeddings. Keeps the residual streams of row `last` in `h`.
        Returns the final mix `row_tiles` for the LM head."""
        S, H = self.streams, self.hidden
        if streams is None:
            hs = self.h
        else:
            hs = to_streams(streams, S, H, streams.shape[3] // TILE)
        sq = ttnn.sum(ttnn.multiply(hs, hs), dim=-1, keepdim=True)
        inv = ttnn.rsqrt(
            ttnn.add(
                ttnn.multiply(ttnn.sum(sq, dim=1, keepdim=True), 1 / (S * H)), self.eps
            )
        )
        hn = ttnn.multiply(ttnn.multiply(hs, inv), self.g_hidden)
        branch = ttnn.matmul(hn, self.fc_hidden, compute_kernel_config=HIFI3)
        en = ttnn.multiply(
            ttnn.rms_norm(step.embed, epsilon=self.eps), self.g_embedding
        )
        emb = ttnn.matmul(en, self.fc_embedding, compute_kernel_config=HIFI3)
        x = from_streams(ttnn.add(branch, emb), S, H, keep_rows)
        x, y, w = self.layer.decode(x, None, None, step, state)
        mixed, out, _ = self.ops.hyper(x, self.final_hyper, y, w)
        _free(x, y, w)
        hs = to_streams(out, S, H, keep_rows)
        out.deallocate(True)
        if last:
            row = ttnn.matmul(self.pick[last], hs, compute_kernel_config=HIFI4)
            hs.deallocate(True)
            hs = row
        ttnn.copy(hs, self.h)
        hs.deallocate(True)
        return mixed

    def prefill(self, streams, embed, batch: Prefill, state):
        """Write the KV cache of the rows of a prefill pass: streams, the target's residual
        [1, S, T, H] after the final mix; embed [1, 1, T, H], the embeddings of the next tokens.
        The drafts of these rows are not needed, so the layer stops at its attention's K and V."""
        S, H = self.streams, self.hidden
        sq = ttnn.sum(ttnn.multiply(streams, streams), dim=-1, keepdim=True)
        inv = ttnn.rsqrt(
            ttnn.add(
                ttnn.multiply(ttnn.sum(sq, dim=1, keepdim=True), 1 / (S * H)), self.eps
            )
        )
        hn = ttnn.multiply(ttnn.multiply(streams, inv), self.g_hidden)
        branch = ttnn.matmul(hn, self.fc_hidden, compute_kernel_config=HIFI3)
        hn.deallocate(True)
        en = ttnn.multiply(ttnn.rms_norm(embed, epsilon=self.eps), self.g_embedding)
        emb = ttnn.matmul(en, self.fc_embedding, compute_kernel_config=HIFI3)
        x = ttnn.add(branch, emb)
        _free(branch, emb, en)
        layer = self.layer
        mixed, _, w = self.ops.hyper.prefill(x, layer.attn_hyper)
        _free(x, w)
        assert layer.self_attn is not None
        k_cache, v_cache = state[0]
        layer.self_attn.fill(mixed, k_cache, v_cache, batch.rows)
        mixed.deallocate(True)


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
    ):
        """draft_vocab: the drafter ranks only the first `draft_vocab` token ids, which byte-level
        BPE orders by merge, so roughly by frequency."""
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
        self.split = 1 + max(ple_layers, default=-1)
        self.prefetcher = Prefetcher(place)
        for layer in self.layers[self.split :]:
            layer.plan(self.prefetcher)
        self.final_hyper = ops.upload_hyper(weights, PREFIX + "hyper_connection_mixer.")
        self.drafter = Drafter(loader, weights, cfg, ops) if mtp else None

        table = weights.tensor("lm_head.weight")
        self.head = Head(place, loader, table)
        self.draft_head = None
        if mtp:
            vocab = draft_vocab or self.vocab
            name = "lm_head_bfp4" + ("" if vocab == self.vocab else f"_{vocab}")
            self.draft_head = Head(place, loader, table[:vocab], ttnn.bfloat4_b, name)
        # host RAM: a mapped table would fault on the first use of a token
        self.embeddings = weights.tensor(PREFIX + "embed_tokens.weight").clone()
        _lock(self.embeddings)
        self.embedding_rows = self.embeddings.view(torch.uint16).numpy()
        positions = max_seq_len + MARGIN
        self.rope_tables = [
            self._replicated(t.reshape(1, 1, positions, -1), ttnn.ROW_MAJOR_LAYOUT)
            for t in rope_tables(cfg, positions)
        ]
        self.ple_table = HostPLE(snapshot)
        self.logit_buffers = {}  # by rows
        self.traces = {}  # by graph: (trace id, outputs)
        self.keep_hosts = {}  # host values of `Step.ple_keep`
        self.buffers = {}  # see `_buffer`
        self.steps: dict[int, Step] = {}
        self.draft_steps: dict[tuple, Step] = {}
        blocks = -(-positions // block_size)
        self.table_width = blocks
        # Chunked SDPA reads table rows of a multiple of 32 bytes.
        self.table = list(range(blocks)) + [0] * (-blocks % 8)
        self.page_table = self._replicated(
            torch.tensor([self.table], dtype=torch.int32), dtype=ttnn.int32
        )
        self.states = [
            layer.new_state(mesh, blocks, block_size) for layer in self.layers
        ]
        self.draft_state = []
        if self.drafter is not None:
            self.draft_state = self.drafter.layer.new_state(mesh, blocks, block_size)
        self.written: list[
            int
        ] = []  # the token at each position of the attention caches
        self.write_logits = False
        self.pending = (
            None  # the logits buffer of the last step and its rows, see `logits`
        )
        self.saved: list[list[ttnn.Tensor]] = []  # snapshot buffers, see `prepare`
        self.reset()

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

    def _recurrent(self) -> list[ttnn.Tensor]:
        """The state tensors besides the attention caches: GDN and PLE histories."""
        out = []
        for state in self.states:
            for t in state:
                if isinstance(t, GdnCache):
                    out += vars(t).values()
                elif not isinstance(t, tuple):
                    out.append(t)
        return out

    def reset(self):
        """Start a new sequence: zero the recurrent states in place, so that the traces keep their
        addresses. The attention caches need no zeros: steps read only the positions before them."""
        for t in self._recurrent():
            ttnn.multiply(t, 0.0, output_tensor=t)
        self.tokens: list[int] = []  # the committed tokens
        self.position = 0
        self.last_rows = 0
        self.keep = 0

    def snapshot(self, slot: int) -> Snapshot:
        """Copy the sequence state into the buffers of `slot`."""
        for src, dst in zip(self._recurrent(), self.saved[slot], strict=True):
            ttnn.copy(src, dst)
        return Snapshot(slot, list(self.tokens), self.keep, self.last_rows)

    def restore(self, snap: Snapshot) -> bool:
        """Continue the sequence of `snap`; False if the attention caches lost its tokens."""
        if self.written[: len(snap.tokens)] != snap.tokens:
            return False
        for src, dst in zip(self.saved[snap.slot], self._recurrent(), strict=True):
            ttnn.copy(src, dst)
        self.tokens = list(snap.tokens)
        self.position = len(self.tokens)
        self.keep, self.last_rows = snap.keep, snap.last_rows
        return True

    # -- steps ---------------------------------------------------------------

    def new_step(self, rows: int) -> Step:
        """Device inputs of a step of `rows` tokens, to load with `load_step`."""
        assert rows in STEP_ROWS

        def zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT):
            return self._replicated(torch.zeros(shape), layout, dtype)

        ints = ttnn.int32
        return Step(
            x=zeros((1, 1, self.streams * self.hidden // TILE, TILE * rows)),
            embed=zeros((1, 1, TILE, self.hidden), layout=ttnn.TILE_LAYOUT),
            cur_pos=zeros((rows,), ints),
            rope=(*self.rope_tables, zeros((1, rows), ttnn.uint32)),
            page_table=zeros((rows, self.table_width), ints),
            update_pos=[zeros((rows,), ints) for _ in range(rows)]
            if rows > 1
            else None,
            meta=zeros((1, 1, 1, 8), ttnn.uint32),
            ple=zeros(
                (1, 1, TILE, self.cfg.ple_embed_dim or 0), layout=ttnn.TILE_LAYOUT
            ),
            ple_keep=zeros((1, self.streams, TILE, 2 * TILE), layout=ttnn.TILE_LAYOUT),
            rows=rows,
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

    def ple_rows(self, tokens: list[int], before: tuple[int, ...] = ()) -> torch.Tensor:
        """The n-gram rows [R, E] of `tokens`, which follow the accepted tokens and `before`."""
        history = ([self.cfg.eos_token_id] * 2 + self.tokens[-2:] + list(before))[-2:]
        return self.ple_table.lookup(
            torch.tensor(tokens)[None], torch.tensor([history])
        )[0]

    def _buffer(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        """A reused BF16 host buffer: fresh allocations of this size cost page faults."""
        key = (name, shape)
        if key not in self.buffers:
            self.buffers[key] = torch.zeros(shape, dtype=torch.bfloat16)
        return self.buffers[key]

    def _ints(self, t, values, dtype=ttnn.int32):
        value = torch.tensor(values, dtype=torch.int32).reshape(tuple(t.shape))
        self._write(t, value, dtype)

    def load_positions(self, step: Step, first: int, active: int | None = None):
        """Write the positions first, first + 1, ... of the step's tokens. They do not depend on
        the tokens, so the host writes them while the graph before the step runs. Rows from
        `active` on are inactive: they write no cache and route to no expert."""
        active = step.rows if active is None else active
        rope = list(range(first, first + step.rows))
        assert rope[active - 1] < self.max_seq_len
        rope = [min(p, self.max_seq_len - 1) for p in rope]
        pos = [p if r < active else -1 for r, p in enumerate(rope)]
        self._ints(step.cur_pos, pos)
        self._ints(step.rope[2], rope, ttnn.uint32)
        if not step.loaded:  # one sequence: the page tables stay
            self._ints(step.page_table, [list(range(self.table_width))] * step.rows)
            step.loaded = True
        for r, t in enumerate(step.update_pos or []):
            self._ints(t, [p if r == q else -1 for q, p in enumerate(pos)])

    def load_state(self, step: Step):
        """Write how much of the last target step continues, after `accept`."""
        meta = torch.zeros(1, 1, 1, 8, dtype=torch.int32)
        meta[..., 0], meta[..., 1] = self.keep, max(self.last_rows, 1)
        self._write(step.meta, meta, ttnn.uint32)
        if self.keep not in self.keep_hosts:
            block = next(layer.ple for layer in self.layers if layer.ple is not None)
            value = block.keep_host(self.keep)
            self.keep_hosts[self.keep] = self._host(value, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(self.keep_hosts[self.keep], step.ple_keep)

    def load_tokens(
        self,
        step: Step,
        tokens: list[int],
        target: bool = True,
        ple: bool = True,
    ):
        """Write the inputs of `tokens` into `step`: a target step, or a drafter step. Without
        `ple`, the n-gram rows of a target step come later, with `load_ple`."""
        rows = step.rows
        assert len(tokens) == rows
        # numpy: a torch gather wakes its thread pool, which costs more than the gather
        emb = torch.from_numpy(self.embedding_rows[tokens]).view(
            torch.bfloat16
        )  # [R, H]
        if not target:
            embed = self._buffer("embed", (1, 1, TILE, self.hidden))
            embed[0, 0, :rows] = emb
            self._write(step.embed, embed, layout=ttnn.TILE_LAYOUT)
            return
        self._write(step.x, to_row_tiles(emb.repeat(1, self.streams)))
        if ple:
            self.load_ple(step, self.ple_rows(tokens))

    def load_ple(self, step: Step, ple: torch.Tensor):
        """Write the n-gram rows [R, E] of a target step."""
        e = self._buffer(f"ple{step.rows}", (1, 1, TILE, self.cfg.ple_embed_dim or 0))
        e[0, 0, : step.rows] = ple
        self._write(step.ple, e, layout=ttnn.TILE_LAYOUT)

    def load_step(self, step: Step, tokens: list[int], first: int, target: bool = True):
        """Write all the inputs of `tokens` at positions first, first + 1, ... into `step`."""
        self.load_positions(step, first)
        if target:
            self.load_state(step)
        self.load_tokens(step, tokens, target)

    # -- prefill -------------------------------------------------------------

    def rewind(self):
        """Uncommit the last target step's tokens: its GDN and PLE states are not folded in yet, so
        a prefill pass can run them again from the state before the step."""
        self.position -= self.keep
        del self.tokens[self.position :]
        self.keep = self.last_rows = 0

    def prefill_pass(self, rows: list[int], after: list[int] | None = None):
        """Commit `rows`, the tokens from `position` on, in one pass of TTNN ops on [*, T, *]
        rows; needs `keep` 0 (see `rewind`). With `after`, the token after each row, the drafter's
        KV cache covers the rows too."""
        assert self.keep == 0
        first, n = self.position, len(rows)
        T = next((t for t in PREFILL_ROWS if t >= n), -(-n // TILE) * TILE)
        assert first + T <= self.max_seq_len + MARGIN - GRID
        S, H = self.streams, self.hidden
        tile = ttnn.TILE_LAYOUT

        def put(t, dtype=ttnn.bfloat16, layout=tile):
            return self._replicated(t, layout, dtype)

        def embeddings(tokens: list[int]) -> torch.Tensor:
            out = torch.zeros(1, 1, T, H, dtype=torch.bfloat16)
            out[0, 0, : len(tokens)] = torch.from_numpy(
                self.embedding_rows[tokens]
            ).view(torch.bfloat16)
            return out

        x = put(embeddings(rows).expand(1, S, T, H).contiguous())
        e = torch.zeros(1, 1, T, self.cfg.ple_embed_dim or 0)
        e[0, 0, :n] = self.ple_rows(rows)
        mask = torch.zeros(1, 1, T, 1)
        mask[0, 0, :n] = 1.0
        lead = first % GRID
        block = (first - lead) // self.block_size
        dim = self.cfg.head_dim
        cos, sin = (
            ttnn.to_layout(
                ttnn.slice(t, [0, 0, first, 0], [1, 1, first + T, dim]), tile
            )
            for t in self.rope_tables
        )
        fill = self.table[block:]
        fill += [0] * (-len(fill) % 8)
        attention = PrefillRows(
            first=first,
            lead=lead,
            cos=cos,
            sin=sin,
            page_table=self.page_table,
            fill_table=put(
                torch.tensor([fill], dtype=torch.int32),
                ttnn.int32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            start=put(
                torch.tensor([first - lead], dtype=torch.int32),
                ttnn.int32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            block=self.table[block],
        )
        tail = torch.zeros(1, 1, TILE, T)
        for i in range(3):
            tail[0, 0, i, n - 3 + i] = 1.0
        batch = Prefill(n, put(mask), put(tail), put(e), attention)
        self.place.split_grid(False)
        y = w = None
        for layer, state in zip(self.layers, self.states, strict=True):
            x, y, w = layer.prefill(x, y, w, batch, state)
        if after is not None and self.drafter is not None:
            assert len(after) == n
            yw = ttnn.multiply(y, w)
            streams = ttnn.add(x, yw)
            yw.deallocate(True)
            embed = put(embeddings(after))
            self.drafter.prefill(streams, embed, batch, self.draft_state)
            _free(streams, embed)
        _free(x, y, w)
        self.written[first : first + n] = rows
        self.tokens += rows
        self.position += n

    def _layers(self, first: int, end: int, step: Step, x, y=None, w=None):
        for i in range(first, end):
            x, y, w = self.layers[i].decode(x, y, w, step, self.states[i])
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
        self.prefetcher.start()
        x, y, w = self._layers(self.split, len(self.layers), step, x, y, w)
        self.prefetcher.stop()
        mixed, streams, _ = self.ops.hyper(x, self.final_hyper, y, w)
        _free(x, y, w)
        return streams, self._head(mixed, step.rows, logits)

    def _head(self, mixed, rows: int, logits: bool) -> ttnn.Tensor:
        """The best pairs, or with `logits` the logits buffer."""
        buffer = None
        if logits:
            if rows not in self.logit_buffers:
                self.logit_buffers[rows] = self.head.program.allocate_logits(rows)
            buffer = self.logit_buffers[rows]
        best = self.head.program(mixed, self.head.weight, buffer)
        mixed.deallocate(True)
        if buffer is None:
            return best
        best.deallocate(True)
        return buffer

    def greedy(self, best, rows: int) -> list[int]:
        """The most likely token of every row from the best pairs of both chips."""
        return self.head.winners(best, rows).tolist()

    def host_logits(self, buffer, rows: int) -> torch.Tensor:
        out = ttnn.to_torch(
            buffer, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1)
        )
        return out.reshape(rows, -1).float()

    def accept(self, tokens: list[int], keep: int):
        """Account for a target step of `tokens` of which the first `keep` continue the sequence."""
        self.tokens += tokens[:keep]
        self.position += keep
        self.last_rows = len(tokens)
        self.keep = keep

    def draft_graph(self, streams, step: Step, last: int = 0):
        """The drafter's device graph on the first `step.rows` rows of the target streams, or with
        `streams` None on the last draft. Keeps row `last` for the next draft."""
        assert self.drafter is not None
        assert self.draft_head is not None
        rows = 1 if streams is None else step.rows
        mixed = self.drafter.forward(streams, step, self.draft_state, rows, last)
        best = self.draft_head.program(mixed, self.draft_head.weight)
        mixed.deallocate(True)
        return best

    # -- traces --------------------------------------------------------------

    def prepare(
        self,
        target=STEP_ROWS,
        depth: int = 0,
        write_logits: bool = False,
        snapshots: int = 0,
    ):
        """Allocate the step inputs and up to `snapshots` snapshot buffers, compile the graphs and capture
        them as traces: the target steps of `target` rows, writing the best pairs or with
        `write_logits` the logits, and with `depth` drafts the drafter's graphs for `advance`. Allocations after a
        capture could take the addresses of the traces' intermediates, so every persistent tensor
        comes first."""
        mesh = self.mesh
        self.write_logits = write_logits
        drafts = set()
        if depth:
            assert self.drafter is not None
            assert depth + 1 in target, depth
            drafts = {(r, r) for r in target} | {
                (depth + 1, k) for k in range(1, depth + 2)
            }
        chain = depth > 1
        self.steps = {r: self.new_step(r) for r in target}
        self.draft_steps = {k: self.new_step(step_rows(k[1])) for k in drafts}
        if chain:
            self.draft_steps[("chain",)] = self.new_step(1)
        self.saved = []
        while len(self.saved) < snapshots and self._dram_free() > SPARE_DRAM:
            self.saved.append([ttnn.clone(t) for t in self._recurrent()])
        for step in self.steps.values():  # valid inputs to compile with
            self.load_step(step, [0] * step.rows, 0)
        for step in self.draft_steps.values():
            self.load_step(step, [0] * step.rows, 0, target=False)
        for r in set(target) | {step_rows(k[1]) for k in drafts}:
            self.logit_buffers.setdefault(r, self.head.program.allocate_logits(r))
            for layer in self.layers:
                if layer.ple is not None:
                    layer.ple._taps(r)  # noqa: SLF001 - its constant inputs

        def capture(key, run):
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            out = run()
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
            self.traces[key] = (trace, out)
            return out

        place = self.place
        streams = {}
        for r in target:
            step = self.steps[r]
            head = self.forward_head(step, *self.forward_embed(step))  # compiles
            place.split_grid(True)
            streams_out, head_out = self.forward_tail(step, *head, logits=write_logits)
            streams_out.deallocate(True)
            if not write_logits:
                head_out.deallocate(True)
            place.split_grid(False)
            # A graph frees the outputs of the one before, whose addresses later graphs may take.
            # Only the next graph reads them, right after.
            embed = capture(("embed", r), partial(self.forward_embed, step))
            head = capture(("head", r), partial(self.forward_head, step, *embed))
            place.split_grid(True)
            tail = capture(
                ("target", r),
                partial(self.forward_tail, step, *head, logits=write_logits),
            )
            place.split_grid(False)
            streams[r] = tail[0]
        for r, k in sorted(drafts):
            run = partial(self.draft_graph, streams[r], self.draft_steps[r, k], k - 1)
            first = run()  # compiles the programs
            first.deallocate(True)
            capture(("draft", r, k), run)
        if chain:
            run = partial(self.draft_graph, None, self.draft_steps[("chain",)])
            first = run()
            first.deallocate(True)
            capture(("chain",), run)
        self.reset()

    def compile_prefill(self):
        """Run a prefill pass of every size once, so that a request does not wait for the programs.
        A pass's attention grid holds T rows plus up to 63 earlier ones, in three sizes."""
        for rows in PREFILL_ROWS:
            for lead in (0, TILE // 2, TILE + TILE // 2):
                self.reset()
                self.position = lead
                self.prefill_pass([0] * rows, [0] * rows if self.drafter else None)
        self.reset()
        ttnn.synchronize_device(self.mesh)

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

    def launch_target(self, rows: int, ple=None):
        """Start a target step of `rows` rows: returns its (streams, best pairs). ple: a function
        that writes the n-gram rows, which runs while the layers before the PLE layer run."""
        self.launch(("embed", rows))
        if ple is not None:
            ple()
        self.launch(("head", rows))
        self.place.split_grid(True)
        out = self.launch(("target", rows))
        self.place.split_grid(False)
        return out

    # -- generation ----------------------------------------------------------

    def logits(self) -> torch.Tensor:
        """The logits of the rows of the last `advance`, with `write_logits`."""
        assert self.pending is not None
        buffer, rows = self.pending
        return self.host_logits(buffer, step_rows(rows))[:rows]

    def chain(self, drafts: list[int], depth: int) -> list[int]:
        """Extend the drafts of the token at `position` by drafts from the last one, up to `depth`."""
        step = self.draft_steps.get(("chain",))
        while len(drafts) < depth:
            assert step is not None
            self.load_positions(step, self.position + len(drafts) - 1)
            self.load_tokens(step, drafts[-1:], target=False)
            best = self.launch(("chain",))
            drafts.append(self.greedy(best, 1)[0])
        return drafts

    def advance(
        self,
        rows: list[int],
        *,
        verify: bool = False,
        next_token: int | None = None,
        depth: int = 0,
    ):
        """Run a target step on `rows`, the tokens from `position` on, and commit them up to the
        first wrong draft when the rows after the first are drafts (`verify`).

        Returns (the target's next token after each kept row, or with `write_logits` nothing: see
        `logits`; the drafts of the tokens after the kept rows). With `depth`, the drafter reads the
        kept rows and the token after each: the next row, then `next_token` (a known prompt token)
        or the target's own token. It chains drafts up to `depth`.

        With `next_token`, the step's tokens are known already, so it returns nothing and reads
        nothing back: the host goes on to the next step while the device runs this one."""
        active = len(rows)
        size = step_rows(active)
        rows = rows + rows[-1:] * (size - active)  # inactive rows
        first = self.position
        step = self.steps[size]
        self.load_positions(step, first, active)
        self.load_state(step)
        self.load_tokens(step, rows, ple=False)

        def ple():  # while the layers before the PLE layer run
            self.load_ple(step, self.ple_rows(rows))

        _, out = self.launch_target(size, ple)
        self.written[first : first + active] = rows[:active]
        if self.write_logits:
            self.accept(rows, active)
            self.pending = (out, active)
            return [], []
        if next_token is not None:
            assert not verify
            self.accept(rows, active)
            if depth:  # only for the drafter's KV cache
                self._draft(size, active, rows[1:active] + [next_token], first)
            return [], []
        got = self.greedy(out, size)
        keep = active
        if verify:
            keep = next((i for i in range(1, active) if got[i - 1] != rows[i]), active)
        self.accept(rows, keep)
        drafts = []
        if depth:
            best = self._draft(size, keep, rows[1:keep] + [got[keep - 1]], first)
            room = self.max_seq_len - self.position
            drafts = self.chain([self.greedy(best, keep)[-1]], min(depth, room))
        return got[:keep], drafts

    def _draft(self, size: int, keep: int, tokens: list[int], first: int):
        """Launch the drafter on the first `keep` rows of the last target step of `size` rows, with
        `tokens`, the token after each. Returns its best pairs."""
        key = (size, keep)
        draft = self.draft_steps[key]
        tokens += tokens[-1:] * (draft.rows - keep)  # inactive rows
        self.load_positions(draft, first, keep)
        self.load_tokens(draft, tokens, target=False)
        return self.launch(("draft", *key))

    def prefill(self, tokens: list[int], stop: int, depth: int = 0):
        """Commit the known `tokens` from `position` to `stop`: prefill passes for all but the last
        token of a long span, then the largest steps. With `depth`,
        the drafter reads them too, and drafts `depth` tokens after `stop` if it is the end of
        `tokens`. Returns the last `advance` result."""
        assert stop <= len(tokens)
        if stop - self.position > PREFILL_MIN:
            self.rewind()  # the pass runs the last step's rows again
        while stop - 1 - self.position >= PREFILL_MIN:
            first = self.position
            end = min(stop - 1, first + PREFILL_ROWS[-1])
            after = tokens[first + 1 : end + 1] if depth else None
            self.prefill_pass(tokens[first:end], after)
        out = None
        while self.position < stop:
            first = self.position
            end = first + max(r for r in self.steps if first + r <= stop)
            known = end < len(tokens)
            out = self.advance(
                tokens[first:end],
                next_token=tokens[end] if known else None,
                depth=min(depth, 1) if known else depth,
            )
        return out

    def generate(
        self, prompt: list[int], count: int, depth: int = 0, fresh: bool = True
    ):
        """Greedy decode of `count` tokens after `prompt` with `depth` drafts per step, on the
        traces of `prepare`; without `fresh`, from the committed tokens, which start `prompt`.
        Returns (tokens, target steps of the decode, decode seconds)."""
        if fresh:
            self.reset()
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

"""Qwen4 decode on the device: one sequence, steps of 1 to 8 tokens, with MTP drafts.

The host looks up the step's token embeddings and n-gram rows, so a step starts from the
embeddings repeated over the residual streams and runs the 40 decoder layers. Each layer mixes the
streams into the block input (`HyperMix`), runs the GDN or QSA block, mixes again with the block
output injected, and runs the MoE block, whose output the next mix injects. The final mixer feeds
the LM head. The residual streams stay replicated on both chips; the blocks split their heads and
experts over the chips and exchange partial sums. Layer 1 also adds the PLE block's n-gram features.

The MTP layer (`Drafter`) drafts the token after the next from the target's residual streams and the
next token. A target step verifies the last token and a draft as two rows; the next step keeps the
draft's row of the recurrent states only if the draft was right (see `Step.keep`).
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
from tt_models.models.gemma4.ops.dram_linear import linear_blocks
from tt_models.models.gemma4.ops.lm_head import LmHead
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.gemma4.ops.prefetch import Item, Prefetcher
from tt_models.models.qwen4.attention import Attention, AttentionOps, rope_tables
from tt_models.models.qwen4.checkpoint import Weights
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

    def forward(self, streams, step: Step, state, keep_rows: int):
        """streams: the target's residual `row_tiles` of R rows, of which the first `keep_rows`
        continue; step: the drafter's step of those rows, with the next tokens' embeddings.
        Returns the final mix `row_tiles` for the LM head."""
        S, H = self.streams, self.hidden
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
        mixed, streams, _ = self.ops.hyper(x, self.final_hyper, y, w)
        _free(x, y, w, streams)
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
    ):
        """draft_vocab: the drafter ranks only the first `draft_vocab` token ids, which byte-level
        BPE orders by merge, so roughly by frequency."""
        self.mesh = mesh
        raw = json.loads((snapshot / "config.json").read_bytes())["text_config"]
        self.cfg = cfg = Qwen4ExpTextConfig.from_dict(raw)
        self.weights = weights = Weights(snapshot)
        self.tp = mesh.get_num_devices()
        self.hidden = H = cfg.hidden_size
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
        self.ple_at = min(ple_layers, default=0)  # the host writes the n-gram rows before it
        self.split = 1 + max(ple_layers, default=-1)
        self.prefetcher = Prefetcher(place)
        for layer in self.layers[self.split :]:
            layer.plan(self.prefetcher)
        self.final_hyper = ops.upload_hyper(weights, PREFIX + "hyper_connection_mixer.")
        self.drafter = Drafter(loader, weights, cfg, ops) if mtp else None

        def head(dtype, name, vocab=self.vocab):
            assert vocab % (self.tp * TILE) == 0
            program = LmHead(place, H, vocab // self.tp, dtype)
            weight = loader.put(
                name,
                lambda: linear_blocks(
                    list(
                        weights.tensor("lm_head.weight")[:vocab]
                        .T.chunk(self.tp, dim=-1)
                    ),
                    program.cols,
                ),
                dtype,
                shard_dim=0,
                memory_config=program.memory_config(),
            )
            return program, weight

        self.lm_head, self.lm_head_weight = head(ttnn.bfloat8_b, "lm_head")
        # Drafts need not be exact, only likely: the drafter's copy of the head reads half the bytes.
        self.draft_head, self.draft_head_weight = None, None
        if mtp:
            vocab = draft_vocab or self.vocab
            name = "lm_head_bfp4" + ("" if vocab == self.vocab else f"_{vocab}")
            self.draft_head, self.draft_head_weight = head(ttnn.bfloat4_b, name, vocab)
        # host RAM: a mapped table would fault on the first use of a token
        self.embeddings = weights.tensor(PREFIX + "embed_tokens.weight").clone()
        _lock(self.embeddings)
        self.embedding_rows = self.embeddings.view(torch.uint16).numpy()
        self.rope_tables = [
            self._replicated(t.reshape(1, 1, max_seq_len, -1), ttnn.ROW_MAJOR_LAYOUT)
            for t in rope_tables(cfg, max_seq_len)
        ]
        self.ple_table = HostPLE(snapshot)
        self.logits = {}  # buffers by rows
        self.traces = {}  # by graph: (trace id, outputs)
        self.keep_hosts = {}  # host values of `Step.ple_keep`
        self.buffers = {}  # see `_buffer`
        self.steps: dict[int, Step] = {}
        self.draft_steps: dict[tuple[int, int], Step] = {}
        blocks = -(-max_seq_len // block_size)
        self.table_width = blocks
        self.states = [
            layer.new_state(mesh, blocks, block_size) for layer in self.layers
        ]
        self.draft_state = []
        if self.drafter is not None:
            self.draft_state = self.drafter.layer.new_state(mesh, blocks, block_size)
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

    def reset(self):
        """Start a new sequence: zero the recurrent states in place, so that the traces keep their
        addresses. The attention caches need no zeros: steps read only the positions before them."""
        zero = []
        for state in self.states:
            for t in state:
                if isinstance(t, GdnCache):
                    zero += vars(t).values()
                elif not isinstance(t, tuple):
                    zero.append(t)
        for t in zero:
            ttnn.multiply(t, 0.0, output_tensor=t)
        self.position = 0
        self.last_rows = 0
        self.keep = 0
        self.ngram = None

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
        history = [] if self.ngram is None else self.ngram[0].tolist()
        if self.ngram is None:
            history = [self.cfg.eos_token_id] * 2
        history = torch.tensor((history + list(before))[-2:])[None]
        return self.ple_table.lookup(torch.tensor(tokens)[None], history)[0]

    def _buffer(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        """A reused BF16 host buffer: fresh allocations of this size cost page faults."""
        key = (name, shape)
        if key not in self.buffers:
            self.buffers[key] = torch.zeros(shape, dtype=torch.bfloat16)
        return self.buffers[key]

    def _ints(self, t, values, dtype=ttnn.int32):
        value = torch.tensor(values, dtype=torch.int32).reshape(tuple(t.shape))
        self._write(t, value, dtype)

    def load_positions(self, step: Step, first: int):
        """Write the positions first, first + 1, ... of the step's tokens. They do not depend on
        the tokens, so the host writes them while the graph before the step runs."""
        pos = list(range(first, first + step.rows))
        assert pos[-1] < self.max_seq_len
        self._ints(step.cur_pos, pos)
        self._ints(step.rope[2], pos, ttnn.uint32)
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
        emb = torch.from_numpy(self.embedding_rows[tokens]).view(torch.bfloat16)  # [R, H]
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

    def load_step(
        self, step: Step, tokens: list[int], first: int, target: bool = True
    ):
        """Write all the inputs of `tokens` at positions first, first + 1, ... into `step`."""
        self.load_positions(step, first)
        if target:
            self.load_state(step)
        self.load_tokens(step, tokens, target)

    def forward(self, step: Step, logits: bool = False):
        """The target's device graph of a step, eager and without the prefetcher. Returns (the
        residual streams before the final mix, the logits buffer or the best (value, token) pairs)."""
        head = self.forward_head(step, *self.forward_embed(step))
        return self.forward_tail(step, *head, logits, prefetch=False)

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

    def forward_tail(self, step: Step, x, y, w, logits=False, prefetch=True):
        """The other layers and the head; with `prefetch` the grid must be split."""
        if prefetch:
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
            if rows not in self.logits:
                self.logits[rows] = self.lm_head.allocate_logits(rows)
            buffer = self.logits[rows]
        best = self.lm_head(mixed, self.lm_head_weight, buffer)
        mixed.deallocate(True)
        if buffer is None:
            return best
        best.deallocate(True)
        return buffer

    def greedy(self, best, rows: int) -> list[int]:
        """The most likely token of every row from the best pairs of both chips."""
        pairs = ttnn.to_torch(
            best, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        )
        cells = pairs.reshape(self.tp, -1, 2)[:, :rows]
        scores = cells[..., 0].contiguous().view(torch.float32)
        winners = cells[..., 1].long()
        return winners.gather(0, scores.argmax(0, keepdim=True))[0].tolist()

    def host_logits(self, buffer, rows: int) -> torch.Tensor:
        out = ttnn.to_torch(
            buffer, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1)
        )
        return out.reshape(rows, -1).float()

    def accept(self, tokens: list[int], keep: int):
        """Account for a target step of `tokens` of which the first `keep` continue the sequence."""
        history = ([] if self.ngram is None else self.ngram[0].tolist()) + tokens[:keep]
        if self.ngram is None:
            history = [self.cfg.eos_token_id] * 2 + history
        self.ngram = torch.tensor(history[-2:])[None]
        self.position += keep
        self.last_rows = len(tokens)
        self.keep = keep

    def draft_graph(self, streams, step: Step):
        """The drafter's device graph on the first `step.rows` rows of the target streams."""
        assert self.drafter is not None
        assert self.draft_head is not None
        mixed = self.drafter.forward(streams, step, self.draft_state, step.rows)
        best = self.draft_head(mixed, self.draft_head_weight)
        mixed.deallocate(True)
        return best

    # -- traces --------------------------------------------------------------

    def prepare(
        self, target=STEP_ROWS, drafts=((1, 1), (2, 1), (2, 2), (4, 4), (8, 8))
    ):
        """Allocate the step inputs, compile the graphs and capture them as traces: `target` row
        counts, and (target rows, draft rows) pairs. Allocations after a capture could take the
        addresses of the traces' intermediates, so every persistent tensor comes first."""
        mesh = self.mesh
        if self.drafter is None:
            drafts = ()
        self.steps = {r: self.new_step(r) for r in target}
        self.draft_steps = {k: self.new_step(k[1]) for k in drafts}
        for step in self.steps.values():  # valid inputs to compile with
            self.load_step(step, [0] * step.rows, 0)
        for step in self.draft_steps.values():
            self.load_step(step, [0] * step.rows, 0, target=False)
        for r in set(target) | {k[1] for k in drafts}:
            self.logits.setdefault(r, self.lm_head.allocate_logits(r))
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
            _free(*self.forward_tail(step, *head))
            place.split_grid(False)
            # A graph frees the outputs of the one before, whose addresses later graphs may take.
            # Only the next graph reads them, right after.
            embed = capture(("embed", r), partial(self.forward_embed, step))
            head = capture(("head", r), partial(self.forward_head, step, *embed))
            place.split_grid(True)
            tail = capture(("target", r), partial(self.forward_tail, step, *head))
            place.split_grid(False)
            streams[r] = tail[0]
        for r, k in drafts:
            run = partial(self.draft_graph, streams[r], self.draft_steps[r, k])
            first = run()  # compiles the programs
            first.deallocate(True)
            capture(("draft", r, k), run)
        self.reset()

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

    def step_logits(self, tokens: list[int]) -> torch.Tensor:
        """Teacher-forced, eager: run the next `tokens` of the sequence; returns their logits."""
        step = self.new_step(len(tokens))
        self.load_step(step, tokens, self.position)
        streams, buffer = self.forward(step, logits=True)
        streams.deallocate(True)
        self.accept(tokens, len(tokens))
        return self.host_logits(buffer, len(tokens))

    def generate(self, prompt: list[int], count: int, mtp: bool = True):
        """Greedy decode of `count` tokens after `prompt` on the traces of `prepare`.

        Returns (tokens, target steps of the decode, decode seconds)."""
        self.reset()
        mtp = mtp and self.drafter is not None
        out: list[int] = []
        draft = None
        last = -1
        start = 0
        while start < len(prompt):
            size = next(r for r in STEP_ROWS[::-1] if r <= len(prompt) - start)
            chunk = prompt[start : start + size]
            self.load_step(self.steps[size], chunk, start)
            _, best = self.launch_target(size)
            last = self.greedy(best, size)[-1]
            self.accept(chunk, size)
            if mtp:
                nxt = prompt[start + 1 : start + size + 1]
                nxt += [last] * (size - len(nxt))
                self.load_step(self.draft_steps[size, size], nxt, start, False)
                best = self.launch(("draft", size, size))
                draft = self.greedy(best, size)[-1]
            start += size
        token = last
        out.append(token)
        steps = 0
        rows = [token] if draft is None else [token, draft]
        step = self.steps[len(rows)]
        self.load_positions(step, self.position)
        self.load_state(step)
        head = None
        t0 = time.perf_counter()
        # The host writes every input that does not wait for a token while the graph before runs.
        while len(out) < count:
            first = self.position
            self.load_tokens(step, rows, ple=False)

            def ple(step=step, rows=rows, head=head):
                if head is None:
                    self.load_ple(step, self.ple_rows(rows))
                else:  # the draft's rows, while the first layers run
                    tail = self.ple_rows(rows[1:], tuple(rows[:1]))
                    self.load_ple(step, torch.cat([head, tail]))

            _, best = self.launch_target(len(rows), ple)
            steps += 1
            if mtp:
                for k in range(1, len(rows) + 1):
                    self.load_positions(self.draft_steps[len(rows), k], first)
            got = self.greedy(best, len(rows))
            keep = 2 if len(rows) == 2 and got[0] == rows[1] else 1
            self.accept(rows, keep)
            out += got[:keep]  # with a right draft, got[0] is the draft
            token = out[-1]
            head = None
            if mtp:
                key = (len(rows), keep)
                self.load_tokens(
                    self.draft_steps[key], rows[1:keep] + [token], target=False
                )
                best = self.launch(("draft", *key))
            step = self.steps[2 if mtp else 1]
            self.load_positions(step, self.position)
            self.load_state(step)
            rows = [token]
            if mtp:
                head = self.ple_rows([token])  # while the drafter runs
                draft = self.greedy(best, keep)[-1]
                rows = [token, draft]
        return out[:count], steps, time.perf_counter() - t0

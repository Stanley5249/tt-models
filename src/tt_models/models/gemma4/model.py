"""Gemma 4 26B-A4B text model on a 1x2 Wormhole mesh.

Every chip holds half of the columns of the token embedding for decode, and prefill
looks the rows up in a host copy. The tied LM head is uploaded once, split over the
vocabulary.

The model holds no per-request state: every K/V row lives in vLLM's paged cache
(`kv_cache.py`) at the blocks the caller's page tables name, so requests can be
moved, preempted, resumed and share cached prefixes without telling the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import ttnn
from transformers.models.gemma4 import modeling_gemma4 as hf

from tt_models.common.device import (
    DRAM,
    HIFI3,
    L1,
    TILE,
    WeightLoader,
    norm_weight,
)
from tt_models.common.ops.exchange import MAX_TOKENS
from tt_models.common.ops.guess import ExpertGuess
from tt_models.common.ops.lm_head import LmHead, finish_step
from tt_models.common.ops.norm import gamma_tile_row, rms_norm
from tt_models.common.ops.placement import Placement
from tt_models.common.ops.prefetch import RING_SLOTS, WIDE_RING_SLOTS, Prefetcher
from tt_models.common.ops.sampling import (
    PARAMS,
    SampleHead,
    sample_step,
    sampling_params,
)
from tt_models.common.ops.start import norm_row, start_step
from tt_models.common.ops.tail import ATTENTION, Tail
from tt_models.common.timeline import scope
from tt_models.models.gemma4.attention import Attention, AttentionOps, PrefillGroup
from tt_models.models.gemma4.checkpoint import Checkpoint, WeightSource
from tt_models.models.gemma4.config import Precision
from tt_models.models.gemma4.kv_cache import KvCache
from tt_models.models.gemma4.moe import FeedForward, FeedForwardOps
from tt_models.models.gemma4.reference import embed_scale

if TYPE_CHECKING:
    from collections.abc import Sequence

    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    from tt_models.models.gemma4.kv_cache import LayerKv


DECODE_BATCHES = (1, 2, 4, 8, 16, 32)  # row heights of a tile
PREFETCH_BATCH = 32  # rows of the largest step whose weights are prefetched
GREEDY, SAMPLE, LOGITS = "greedy", "sample", "logits"  # kinds of decode steps
PASS_TOKENS = 1024  # rows of the largest prefill pass
PIECE_ROWS = 64  # a prefill piece pads to a multiple of this, or to one tile
TABLE_WIDTH = 8  # entries that the rows of a page table are a multiple of
SLIDING = "sliding_attention"


def padded_length(seq_len: int, alone: bool = True) -> int:
    """Rows of a prefill piece: one tile when it is short and alone in its pass."""
    if alone and seq_len <= TILE:
        return TILE
    return -(-seq_len // PIECE_ROWS) * PIECE_ROWS


class DecoderLayer:
    def __init__(
        self,
        loader: WeightLoader,
        ckpt: WeightSource,
        cfg: Gemma4TextConfig,
        idx: int,
        precision: Precision,
        ff_ops: FeedForwardOps,
        attn_ops: dict[str, AttentionOps],
    ):
        p = f"layers.{idx}."
        rm = ttnn.ROW_MAJOR_LAYOUT
        self.idx = idx
        assert cfg.layer_types is not None
        self.sliding = cfg.layer_types[idx] == SLIDING
        self.eps = cfg.rms_norm_eps
        self.attn = Attention(
            loader, ckpt, cfg, idx, attn_ops[cfg.layer_types[idx]], precision.attention
        )
        self.ff = FeedForward(loader, ckpt, cfg, idx, ff_ops)
        self.input_ln = loader.put(
            f"L{idx}.input_ln",
            lambda: norm_weight(ckpt.get(p + "input_layernorm.weight")),
            layout=rm,
        )
        self.post_attn_ln = loader.put(
            f"L{idx}.post_attn_ln",
            lambda: norm_weight(ckpt.get(p + "post_attention_layernorm.weight")),
            layout=rm,
        )
        self.g_input, self.g_post_attn = (
            loader.put(
                f"L{idx}.{name}_tiles",
                lambda name=name: gamma_tile_row(ckpt.get(p + name + ".weight")),
            )
            for name in ("input_layernorm", "post_attention_layernorm")
        )
        self.scalar = float(ckpt.get(p + "layer_scalar").float().item())
        self.g_next: ttnn.Tensor | None = (
            None  # the next layer's input norm, set by the model
        )

    def _rms(self, x: ttnn.Tensor, w: ttnn.Tensor):
        return ttnn.rms_norm(
            x,
            weight=w,
            epsilon=self.eps,
            memory_config=DRAM,
            compute_kernel_config=HIFI3,
        )

    def prefill(
        self,
        x: ttnn.Tensor,
        rope: tuple[ttnn.Tensor, ttnn.Tensor],
        kv: LayerKv,
        group: PrefillGroup,
    ):
        """x [1, 1, T, H], which is freed -> the same for the next layer."""
        h = self._rms(x, self.input_ln)
        attn_out = self.attn.prefill(h, rope, kv, group)
        h.deallocate(True)
        a = self._rms(attn_out, self.post_attn_ln)
        attn_out.deallocate(True)
        x2 = ttnn.add(x, a)
        x.deallocate(True)
        a.deallocate(True)
        f = self.ff(x2)
        x3 = ttnn.add(x2, f)
        x2.deallocate(True)
        f.deallocate(True)
        if self.scalar != 1.0:
            x4 = ttnn.mul(x3, self.scalar)
            x3.deallocate(True)
            x3 = x4
        return x3

    def decode(
        self,
        x: ttnn.Tensor,
        h: ttnn.Tensor,
        rope: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor],
        kv: LayerKv,
        page_table: ttnn.Tensor,
        cur_pos: ttnn.Tensor,
    ):
        """x: residual stream, h: its input norm, as `row_tiles`. Returns both for the next layer.

        Every intermediate stays in L1, so a decode trace owns no DRAM scratch that a program
        compiled later could take.
        """
        ff = self.ff
        tail = Tail(
            ATTENTION, self.eps, [self.g_post_attn, ff.g_pre_ff, ff.g_pre_ff2], [x]
        )
        # The attention of a global layer needs the L1 that the units of guessed experts take.
        guess = self.attn.prefetcher.guess if self.attn.shape.sliding else None
        x2, mlp_in, exp_in, router_in = self.attn.decode(
            h, rope, kv, page_table, cur_pos, tail, guess
        )
        h.deallocate(True)
        x.deallocate(True)
        out, h_next = ff.decode(
            x2, mlp_in, exp_in, router_in, self.g_next, self.scalar, cur_pos, guess
        )
        if guess:
            guess.release()
        x2.deallocate(True)
        return out, h_next


@dataclass
class Piece:
    """Positions [pos, end) of one sequence in a prefill pass."""

    tokens: torch.Tensor  # the sequence from position 0
    tables: torch.Tensor  # int32 [groups, width]: its page table in every group
    pos: int
    end: int


class Gemma4TT:
    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        ckpt: WeightSource | None = None,
        cache_root: Path = Path("cache"),
        precision: Precision | None = None,
        max_batch: int = 4,
        max_seq_len: int = 32768,
        block_size: int = 64,
        num_layers: int | None = None,
        expert_guess: Path | None = None,
    ):
        """expert_guess: a fit by `scripts/bench/expert_guess.py`, with which steps of one user guess
        the experts of a layer before its attention and read their weights early."""
        self.mesh = mesh
        self.ckpt = ckpt = ckpt or Checkpoint()
        self.cfg = cfg = ckpt.config
        assert cfg.layer_types is not None
        assert cfg.final_logit_softcapping is not None
        self.layer_types: list[str] = cfg.layer_types
        self.softcap: float = cfg.final_logit_softcapping
        self.precision = precision = precision or Precision()
        self.tp = mesh.get_num_devices()
        if max_batch > MAX_TOKENS:
            raise ValueError(f"a decode batch holds at most {MAX_TOKENS} users")
        # Decode runs at fixed batch sizes; spare rows of the next one stay inactive.
        self.max_batch = next(b for b in DECODE_BATCHES if b >= max_batch)
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.window = cfg.sliding_window
        self.num_layers = num_layers or cfg.num_hidden_layers
        self.hidden = cfg.hidden_size
        self.vocab = cfg.vocab_size

        # "streams": the packed layouts of the stream programs (ops/), which share
        # names but not layouts with earlier caches of the same precision tag.
        cache_dir = (
            Path(cache_root)
            / f"{ckpt.cache_name}-tp{self.tp}-{precision.tag()}-streams"
        )
        loader = WeightLoader(mesh, cache_dir)
        self.place = place = Placement(mesh)
        ff_ops = FeedForwardOps(
            place,
            cfg,
            precision.mlp,
            precision.experts,
            precision.expert_fidelity,
        )
        attn_ops = {
            kind: AttentionOps(
                place, cfg, cfg.layer_types.index(kind), precision.attention
            )
            for kind in dict.fromkeys(cfg.layer_types)
        }
        self.layers = [
            DecoderLayer(loader, ckpt, cfg, i, precision, ff_ops, attn_ops)
            for i in range(self.num_layers)
        ]
        self.prefetcher = Prefetcher(place)
        # The prefetcher streams BFP8 tiles only.
        bfp8 = ttnn.bfloat8_b
        self.prefetch_batch = (
            PREFETCH_BATCH if precision.attention == precision.mlp == bfp8 else 0
        )
        for layer in self.layers:
            layer.attn.plan(self.prefetcher)
            layer.ff.plan(self.prefetcher)
        self.guess: ExpertGuess | None = None
        if expert_guess:
            fit = torch.load(expert_guess, mmap=True)
            self.guess = ExpertGuess(
                place,
                ff_ops.experts,
                [
                    (layer.ff.guess_shards(loader, ckpt, fit[i]), layer.ff.exp_gu)
                    for i, layer in enumerate(self.layers)
                    if layer.attn.shape.sliding
                ],
            )
        self.g_final = loader.put(
            "final_norm_tiles", lambda: gamma_tile_row(ckpt.get("norm.weight"))
        )
        for layer, after in zip(self.layers, self.layers[1:]):
            layer.g_next = after.g_input
        self.layers[-1].g_next = self.g_final
        self.lm_head = LmHead(
            place, self.hidden, self.vocab // self.tp, precision.lm_head
        )
        self.lm_head_stream = self.lm_head.upload(
            loader,
            "lm_head_stream",
            lambda: list(ckpt.get("embed_tokens.weight").T.chunk(self.tp, dim=-1)),
        )
        self.sample_head = SampleHead(
            place, self.hidden, self.vocab // self.tp, precision.lm_head
        )
        self.embed_scale = torch.tensor(embed_scale(self.hidden), dtype=torch.bfloat16)
        # Scaled in BF16 math, as HF does after the lookup. Every chip holds half of
        # the columns for decode; prefill looks the rows up on the host.
        self.embed_host = ckpt.get("embed_tokens.weight") * self.embed_scale
        self.embed_table = loader.put(
            "embed_table_split",
            lambda: self.embed_host[None, None],
            shard_dim=-1,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        # A piece's padding can run PIECE_ROWS rows past the last position.
        self.rope_length = -(-max_seq_len // PIECE_ROWS) * PIECE_ROWS + PIECE_ROWS
        self.rope = self._rope_tables(self.rope_length)
        self.rope_tables = {
            kind: [
                loader.put(
                    f"rope_{kind}_{name}_{self.rope_length}",
                    lambda t=t: t[None, None],
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                for name, t in zip(("cos", "sin"), pair)
            ]
            for kind, pair in self.rope.items()
        }
        self.logits = {}  # by batch size
        self.kv: KvCache | None = None
        self.decoders = {}

    # -- host-side tables ----------------------------------------------------

    def _rope_tables(self, n: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        rotary = hf.Gemma4TextRotaryEmbedding(self.cfg)
        pos = torch.arange(n)[None]
        out = {}
        for kind in (SLIDING, "full_attention"):
            cos, sin = rotary(torch.zeros(1, dtype=torch.float32), pos, kind)
            out[kind] = (
                cos[0].to(torch.bfloat16),
                sin[0].to(torch.bfloat16),
            )  # [n, hd]
        return out

    def _to_device(
        self,
        t: torch.Tensor,
        dtype: ttnn.DataType = ttnn.bfloat16,
        layout: ttnn.Layout = ttnn.TILE_LAYOUT,
    ) -> ttnn.Tensor:
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=DRAM,
        )

    # -- KV cache ------------------------------------------------------------

    def allocate_kv_cache(self, rows: int, tokens: int) -> torch.Tensor:
        """Allocate a standalone KV cache and return its page tables.

        For scripts and tests without vLLM: allocate the layout vLLM would, sized
        for `rows` sequences of up to `tokens` positions, and return their page tables
        [groups, rows, width]. The adapter builds `kv` from vLLM's plan instead.
        """
        # The context is what the cache was sized for; it sets the table width.
        self.max_seq_len = min(self.max_seq_len, -(-tokens // TILE) * TILE)
        shapes = [layer.attn.shape for layer in self.layers]
        types = self.layer_types[: self.num_layers]
        self.use_kv(
            KvCache.standalone(
                self.mesh,
                types,
                shapes,
                self.block_size,
                self.precision.kv_cache,
                rows,
                tokens,
                self._ring_tokens,
            )
        )
        return self.page_tables(rows, tokens)

    def use_kv(self, kv: KvCache) -> None:
        """Take the KV cache, once: decode traces bind its buffers and table width."""
        if self.kv is not None:
            raise RuntimeError("the KV cache is set once per model")
        if kv.grid % PIECE_ROWS:
            raise ValueError(f"a {kv.grid}-token block grid is off the piece grid")
        # Sliding groups index their tables by absolute position, also after vLLM
        # frees the blocks behind the window, while vLLM and the paged ops cap a
        # table at the pool's block count: the pool must hold a table entry for
        # every position.
        entries = -(-self.max_seq_len // min(kv.block_sizes))
        if entries > kv.num_blocks - 1:
            raise ValueError(
                f"a KV pool of {kv.num_blocks} blocks cannot address "
                f"{self.max_seq_len} positions in {min(kv.block_sizes)}-token "
                "blocks; enlarge kv_pool_gib or lower --max-model-len"
            )
        self.kv = kv

    def require_kv(self) -> KvCache:
        """Return the installed KV cache before running a model step."""
        kv = self.kv
        if kv is None:
            raise RuntimeError("the KV cache must be installed first")
        return kv

    @property
    def table_width(self) -> int:
        """The fixed width of the page tables of a step, so traces can replay."""
        # paged ops need fewer blocks per sequence than blocks in the pool
        kv = self.require_kv()
        return -(-self.max_seq_len // min(kv.block_sizes))  # use_kv checked the pool

    def page_tables(self, rows: int, tokens: int) -> torch.Tensor:
        """Disjoint page tables [groups, rows, width] for scripts and warmup."""
        return self.require_kv().tables(
            rows, tokens, self.table_width, self._ring_tokens
        )

    @property
    def _ring_tokens(self) -> int:
        """Sliding positions a script's page table keeps apart: the window behind a
        prefill pass, plus the pass."""
        return self.window + PASS_TOKENS + PIECE_ROWS

    # -- prefill -------------------------------------------------------------

    def prefill(
        self,
        tokens: torch.Tensor,
        start: int,
        tables: torch.Tensor,
        *,
        all_logits: bool = False,
    ) -> torch.Tensor:
        """Compute positions [start, len(tokens)) of one sequence whose cache holds
        [0, start).

        tables: int32 [groups, width], the sequence's page table in every KV-cache
        group. Returns float logits [V] of the last position, or [S, V] of every
        position from `start` with `all_logits` (accuracy studies).
        """
        out = self.prefill_many([(tokens, start, tables)], all_logits=all_logits)
        return out[0]

    def prefill_many(
        self,
        pieces: list[tuple[torch.Tensor, int, torch.Tensor]],
        *,
        all_logits: bool = False,
    ) -> list[torch.Tensor]:
        """Prefill (tokens, start, tables) pieces; the logits of each, as `prefill`.

        The pieces share passes of at most PASS_TOKENS rows, so the weights are read
        once for all of them. Every piece writes its K/V before any piece of its
        pass attends, and every piece reads the K/V from the cache, so a token gets
        the same bits whether its prefix came from the cache, an earlier pass or the
        same pass, and whatever else the pass holds.

        `start` must lie on the block grid (kv.grid): every group then writes from
        the start of a block of its own and never into a block before `start`,
        which can be a prefix-cache block that other requests read. vLLM's prefix
        hits and chunk ends are multiples of that grid.
        """
        grid = self.require_kv().grid
        jobs = []
        for tokens, start, tables in pieces:
            end = tokens.shape[0]
            if not 0 <= start < end or start % grid or end > self.max_seq_len:
                raise ValueError(
                    f"prefill of positions [{start}, {end}) must start on the "
                    f"{grid}-token block grid and end by {self.max_seq_len}"
                )
            jobs.append(Piece(tokens, tables, start, end))
        out: dict[int, torch.Tensor] = {}
        self.place.split_grid(False)
        pending = list(range(len(jobs)))
        while pending:
            parts: list[tuple[int, int]] = []
            room = PASS_TOKENS
            for j in pending:
                job = jobs[j]
                n = job.end - job.pos
                if n > room:  # a pass cut lies on the block grid
                    n = room // grid * grid
                if n <= 0:
                    break
                parts.append((j, n))
                room -= padded_length(n, alone=False)
            x, firsts = self._prefill_pass([(jobs[j], n) for j, n in parts])
            for (j, n), first in zip(parts, firsts):
                job = jobs[j]
                if all_logits:
                    part = ttnn.slice(
                        x, [0, 0, first, 0], [1, 1, first + n, self.hidden]
                    )
                    rows = self._logits(part)
                    part.deallocate(True)
                    out[j] = rows if j not in out else torch.cat([out[j], rows])
                elif job.pos + n == job.end:
                    out[j] = self._last_logits(x, first + n - 1)
                job.pos += n
            x.deallocate(True)
            pending = [j for j in pending if jobs[j].pos < jobs[j].end]
        return [out[j] for j in range(len(jobs))]

    def _prefill_pass(self, parts: list[tuple[Piece, int]]):
        """Prefill n positions of every (piece, n).

        Returns the hidden rows [1, 1, T, H] and the first row of every piece.
        """
        kv = self.require_kv()
        alone = len(parts) == 1
        sizes = [padded_length(n, alone) for _, n in parts]
        total = sum(sizes)
        firsts = [sum(sizes[:i]) for i in range(len(sizes))]
        ids = torch.zeros(total, dtype=torch.long)
        cos_sin: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {
            kind: ([], []) for kind in self.rope
        }
        groups = [PrefillGroup() for _ in range(kv.groups)]
        rm = ttnn.ROW_MAJOR_LAYOUT

        def int_tensor(t: torch.Tensor) -> ttnn.Tensor:
            return self._to_device(t.to(torch.int32)[None], ttnn.int32, rm)

        # Chunked SDPA with a device chunk start reads table rows of a multiple of
        # 32 bytes.
        width = -(-self.table_width // TABLE_WIDTH) * TABLE_WIDTH
        fills = [[] for _ in range(kv.groups)]  # host block ids per group and piece
        for (piece, n), first, size in zip(parts, firsts, sizes):
            pos = piece.pos
            ids[first : first + n] = piece.tokens[pos : pos + n]
            for kind, pair in self.rope.items():
                for out, table in zip(cos_sin[kind], pair):
                    out.append(table[pos : pos + size])
            start = self._to_device(
                torch.tensor([pos], dtype=torch.int32), ttnn.int32, rm
            )
            for g, block in enumerate(kv.block_sizes):
                whole = torch.zeros(width, dtype=torch.int32)
                row = piece.tables[g][: self.table_width]
                whole[: row.shape[0]] = row
                # Padding rows past the table go to the null block 0, which holds
                # no request's data.
                fill = torch.zeros(-(-size // block), dtype=torch.int32)
                blocks = whole[pos // block :][: fill.shape[0]]
                fill[: blocks.shape[0]] = blocks
                fills[g].append((first, size, fill))
                groups[g].reads.append((first, size, int_tensor(whole), start))
        for group, pieces, block in zip(groups, fills, kv.block_sizes):
            # One fill for the whole pass when every piece covers whole blocks.
            if all(s % block == 0 for _, s, _ in pieces):
                pieces = [(0, total, torch.cat([f for _, _, f in pieces]))]
            group.fills = [(f, s, int_tensor(blocks)) for f, s, blocks in pieces]
        ropes = {
            kind: tuple(
                self._to_device(torch.cat(parts_)[None, None]) for parts_ in pair
            )
            for kind, pair in cos_sin.items()
        }
        x = self._to_device(self.embed_host[ids][None, None])
        for i, (layer, layer_kv) in enumerate(zip(self.layers, kv.layers)):
            kind = SLIDING if layer.sliding else "full_attention"
            with scope(f"layer {i}"):
                x = layer.prefill(x, ropes[kind], layer_kv, groups[layer_kv.group])
        for t in [t for pair in ropes.values() for t in pair]:
            t.deallocate(True)
        starts = {id(r[3]): r[3] for r in groups[0].reads}
        for group in groups:
            for f in group.fills:
                f[2].deallocate(True)
            for r in group.reads:
                r[2].deallocate(True)
        for start in starts.values():
            start.deallocate(True)
        return x, firsts

    def _last_logits(self, x: ttnn.Tensor, row: int) -> torch.Tensor:
        h = norm_row(self.place, x, row, self.g_final, self.cfg.rms_norm_eps)
        buffer = self.logits_buffer(1)
        self.lm_head(h, self.lm_head_stream, buffer).deallocate(True)
        h.deallocate(True)
        return self.host_logits(buffer.cpu())[0]

    # -- decode --------------------------------------------------------------

    def decoder(self, batch: int) -> Decoder:
        """The decoder of the smallest of DECODE_BATCHES that holds `batch` rows."""
        size = next((b for b in DECODE_BATCHES if b >= batch), None)
        if size is None or size > self.max_batch:
            raise ValueError(f"no decode step for {batch} rows")
        if size not in self.decoders:
            self.decoders[size] = Decoder(self, size)
        return self.decoders[size]

    def decode(
        self, tokens: torch.Tensor, positions: torch.Tensor, tables: torch.Tensor
    ) -> torch.Tensor:
        """One decode step for B rows; positions -1 marks inactive rows.

        tables: int32 [groups, B, width]. Returns float logits [B, V].
        """
        rows = tokens.shape[0]
        decoder = self.decoder(rows)
        decoder.load(tokens, positions, tables)
        decoder.step(LOGITS)
        return decoder.read_logits()[:rows]

    # -- head ----------------------------------------------------------------

    def logits_buffer(self, batch: int) -> ttnn.Tensor:
        if batch not in self.logits:
            self.logits[batch] = self.lm_head.allocate_logits(batch)
        return self.logits[batch]

    def _logits(self, x: ttnn.Tensor) -> torch.Tensor:
        """Float logits [rows, V] of the rows of x [1, 1, rows, H]."""
        rows = x.shape[2]
        parts = []
        for start in range(0, rows, TILE):
            end = min(start + TILE, rows)
            part = x
            if rows > TILE:
                part = ttnn.slice(x, [0, 0, start, 0], [1, 1, end, self.hidden])
            h = rms_norm(part, self.g_final, self.cfg.rms_norm_eps)
            if part is not x:
                part.deallocate(True)
            buffer = self.logits_buffer(end - start)
            self.lm_head(h, self.lm_head_stream, buffer).deallocate(True)
            h.deallocate(True)
            parts.append(self.host_logits(buffer.cpu()))
        return torch.cat(parts)

    def host_logits(self, host: ttnn.Tensor) -> torch.Tensor:
        """[B, V] soft-capped float logits from a host copy of a logits buffer."""
        out = ttnn.to_torch(
            host, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1)
        )
        cap = self.softcap
        return torch.tanh(out.float().reshape(-1, self.vocab) / cap) * cap

    def release_traces(self):
        for decoder in self.decoders.values():
            decoder.release()


class Decoder:
    """The decode step of a fixed batch size: persistent device inputs and the traces.

    A step reads the tokens and positions from its input tensors, and writes the
    chosen tokens and the next positions back, so consecutive steps need no host
    input. There are three kinds of steps:

        GREEDY  finds the most likely token, the lowest id of equal ones
        SAMPLE  draws it as the sampling parameters say
        LOGITS  finds the most likely token, and leaves the logits in a row-major buffer
    """

    def __init__(self, model: Gemma4TT, batch: int):
        self.model = model
        self.batch = batch
        self.traces = {}  # by kind
        self.kinds = [LOGITS, SAMPLE, GREEDY]
        self.sampled = False  # whether the steps of the server draw tokens
        self.logits = model.logits_buffer(batch)
        kv = model.require_kv()
        self.groups = kv.groups
        rm = ttnn.ROW_MAJOR_LAYOUT
        b, width = batch, model.table_width
        self.specs = {
            "tokens": (torch.zeros(1, b, dtype=torch.int32), ttnn.uint32),
            "positions": (torch.full((b,), -1, dtype=torch.int32), ttnn.int32),
            "rope_ids": (torch.zeros(1, b, dtype=torch.int32), ttnn.uint32),
            "sampling": (torch.zeros(b, PARAMS, dtype=torch.int32), ttnn.uint32),
        }
        for g in range(kv.groups):
            self.specs[f"pt{g}"] = (
                torch.zeros(b, width, dtype=torch.int32),
                ttnn.int32,
            )
        self.inputs = {
            name: model._to_device(t, dtype, rm)  # noqa: SLF001 - the model's helper
            for name, (t, dtype) in self.specs.items()
        }
        self._tables: list[torch.Tensor | None] = [None] * kv.groups

    def _write(self, name: str, value: torch.Tensor):
        dtype = self.specs[name][1]
        host = ttnn.from_torch(
            value.to(torch.int32).contiguous(),
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.model.mesh),
        )
        ttnn.copy_host_to_device_tensor(host, self.inputs[name])

    def load(self, tokens: torch.Tensor, positions: torch.Tensor, tables: torch.Tensor):
        """Reload every input from the host; rows beyond the given ones stay inactive.

        tables: int32 [groups, rows, width'] page tables.
        """
        rows = tokens.shape[0]
        ids = torch.zeros(1, self.batch, dtype=torch.int32)
        pos = torch.full((self.batch,), -1, dtype=torch.int32)
        ids[0, :rows], pos[:rows] = tokens, positions
        self._write("tokens", ids)
        self._write("positions", pos)
        self._write("rope_ids", pos.clamp(min=0)[None])
        self.load_page_tables(tables)

    def load_page_tables(self, tables: torch.Tensor):
        """Copy the page tables of the groups whose tables changed."""
        width = self.model.table_width
        rows = min(tables.shape[1], self.batch)
        n = min(width, tables.shape[2])
        for g in range(self.groups):
            full = torch.zeros(self.batch, width, dtype=torch.int32)
            full[:rows, :n] = tables[g, :rows, :n]
            last = self._tables[g]
            if last is not None and torch.equal(last, full):
                continue
            self._write(f"pt{g}", full)
            self._tables[g] = full

    def load_sampling(
        self,
        temperature: Sequence[float],
        top_k: Sequence[int],
        top_p: Sequence[float],
        seed: Sequence[int | None],
    ):
        """Parameters of the SAMPLE steps, one value per row, see `sampling_params`."""
        self._write(
            "sampling", sampling_params(self.batch, temperature, top_k, top_p, seed)
        )

    def _graph(self, kind: str):
        m, i = self.model, self.inputs
        if self.batch <= m.prefetch_batch:
            # With more rows, the union of the guesses would need too much L1.
            guess = m.guess if self.batch == 1 else None
            slots = RING_SLOTS if self.batch < 32 else WIDE_RING_SLOTS
            m.prefetcher.start(slots, guess)
        x, h = start_step(
            m.place,
            i["tokens"],
            m.embed_table,
            m.layers[0].g_input,
            m.cfg.rms_norm_eps,
        )
        ropes = {k: (*pair, i["rope_ids"]) for k, pair in m.rope_tables.items()}
        for number, (layer, kv) in enumerate(zip(m.layers, m.require_kv().layers)):
            rope = ropes[SLIDING if layer.sliding else "full_attention"]
            table = i[f"pt{kv.group}"]
            with scope(f"layer {number}"):
                x, h = layer.decode(x, h, rope, kv, table, i["positions"])
        x.deallocate(True)
        m.prefetcher.stop()
        with scope("head"):
            if kind == LOGITS:
                best = m.lm_head(h, m.lm_head_stream, self.logits)
            elif kind == SAMPLE:
                best = m.sample_head(h, m.lm_head_stream)
            else:  # GREEDY: the full head without logits
                best = m.lm_head(h, m.lm_head_stream)
            h.deallocate(True)
        gathered = ttnn.all_gather(
            best,
            dim=2,
            cluster_axis=1,
            memory_config=L1,
            subdevice_id=ttnn.SubDeviceId(0),
        )
        best.deallocate(True)
        state = (i["tokens"], i["positions"], i["rope_ids"])
        if kind == SAMPLE:
            sample_step(m.place, gathered, i["sampling"], *state, m.softcap)
        else:
            finish_step(gathered, *state)
        gathered.deallocate(True)

    def capture(self):
        """Compile the steps, then record them as traces."""
        mesh = self.model.mesh
        self.model.place.split_grid(True)
        for kind in self.kinds:
            self._graph(kind)
        for kind in self.kinds:
            self.traces[kind] = ttnn.begin_trace_capture(mesh, cq_id=0)
            self._graph(kind)
            ttnn.end_trace_capture(mesh, self.traces[kind], cq_id=0)

    def step(self, kind: str = GREEDY):
        """Run a step; `read_tokens` gives its tokens and, after a LOGITS step,
        `read_logits` its logits."""
        self.model.place.split_grid(True)
        if kind in self.traces:
            ttnn.execute_trace(
                self.model.mesh, self.traces[kind], cq_id=0, blocking=False
            )
        else:
            self._graph(kind)

    def copy_out(self, tokens: bool, blocking: bool = True):
        """Host copies of the last step's tokens or logits, without waiting if not blocking."""
        if tokens:  # the same on every chip
            device = ttnn.get_device_tensors(self.inputs["tokens"])[0]
        else:
            device = self.logits
        return device.cpu(blocking=blocking)

    def tokens_from(self, host: ttnn.Tensor) -> torch.Tensor:
        return ttnn.to_torch(host).reshape(-1).to(torch.int32)

    def read_logits(self) -> torch.Tensor:
        return self.model.host_logits(self.copy_out(tokens=False))

    def read_tokens(self) -> torch.Tensor:
        """The tokens [B] of the last step."""
        return self.tokens_from(self.copy_out(tokens=True))

    def release(self):
        for trace in self.traces.values():
            ttnn.release_trace(self.model.mesh, trace)
        self.traces = {}

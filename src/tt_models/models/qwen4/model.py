"""Qwen4 decode on the device: up to `lanes` sequences per step, 1 to 8 tokens each, with MTP drafts.

The host looks up the step's token embeddings and n-gram rows, so a step starts from the
embeddings repeated over the residual streams and runs the 40 decoder layers. Each layer mixes the
streams into the block input (`HyperMix`), runs the GDN or QSA block, mixes again with the block
output injected, and runs the MoE block, whose output the next mix injects. The final mixer feeds
the LM head. The residual streams stay replicated on both chips; the blocks split their heads and
experts over the chips and exchange partial sums. Layer 1 also adds the PLE block's n-gram features.

A step of L lanes and T rows per lane runs L * T rows: lane b's rows are bT .. bT + T - 1, the
tokens of its sequence from its position on. Every lane has GDN and PLE states of its own
(`Lanes.states`), and its attention caches live in blocks of shared paged caches (`Lane.table`), so a
step runs the sequences of several requests at once. Rows a lane does not fill, and lanes without
rows, are inactive: they write no cache or state and route to no expert.

The MTP layer (`Drafter`) drafts the token after the next from the target's residual streams and the
next token, and further tokens from its own residual streams and its last draft. A target step
verifies the last token and its drafts as rows; the next step keeps the rows of the recurrent
states up to the first wrong draft (see `Step.meta`).

`Qwen4TT.prepare` captures the graphs of the steps, which `Engine` runs.
"""

from __future__ import annotations

import json
from array import array
from functools import partial
from typing import TYPE_CHECKING

import torch
import ttnn
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from tt_models.common.device import TILE, WeightLoader
from tt_models.common.ops.head import Head
from tt_models.common.ops.placement import Placement
from tt_models.common.ops.prefetch import RING_SLOTS, Prefetcher
from tt_models.common.ops.program import row_tiles
from tt_models.common.timeline import scope
from tt_models.models.qwen4.attention import DENSE_TOKENS, GRID, KVCache
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.drafter import Drafter
from tt_models.models.qwen4.lanes import Lanes
from tt_models.models.qwen4.layers import DecoderLayer, Ops, free
from tt_models.models.qwen4.ops.hyper import copy_pages
from tt_models.models.qwen4.steps import (
    MARGIN,
    PREFILL_ROWS,
    STEP_ROWS,
    Step,
    StepInputs,
    step_configs,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path


PREFIX = "model.language_model."

# DRAM per chip that the warm-up keeps after the KV cache: the prefill programs' inputs, 17 MiB,
# the routed experts' staging of a pass (`MoeOps.staging`), 36 MiB, and the step graphs' inputs
# and intermediates, 39 MiB with one lane and 57 MiB with four
WARMUP_DRAM = 88 << 20
WARMUP_DRAM_PER_LANE = 6 << 20
# The peak of a prefill pass of 1024 rows, by ttnn graph capture: 64 MiB from 2K to 128K, since
# the sparse attention reads the caches in place and scores 16 MiB of rows at a time, in the GDN
# chunk rule's 25 MiB. Free DRAM splits into blocks, hence the margin.
PASS_DRAM = 66 << 20
MARGIN_DRAM = 24 << 20
DRAFT_VOCAB = 65536  # drafts from more ids are not accepted more often
# prefetcher ring slots of steps of more than 8 rows, whose programs need more L1
WIDE_RING_SLOTS = 10
# the paged caches' data types, and their bytes per 1024 values (a tile)
DTYPES = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
KV_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}


type DraftKey = tuple[int] | tuple[int, int]
type TraceKey = tuple[str, *tuple[int, ...], bool]


def kv_dtypes(name: str) -> tuple[ttnn.DataType, ttnn.DataType]:
    """The (k, v) cache dtypes of "bfp8" (both) or "bfp8/bfp4" (K, then V)."""
    k, _, v = name.partition("/")
    return DTYPES[k], DTYPES[v or k]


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
        draft_kv_dtype: str | None = None,
        idx_dtype: str = "bf16",
    ):
        """draft_vocab: the drafter ranks only the first `draft_vocab` token ids, which byte-level
        BPE orders by merge, so roughly by frequency. lanes: the sequences a step can run.
        kv_blocks: blocks of the paged caches, block 0 being `TRASH`. None gives every lane
        `max_seq_len` positions of its own; 0 leaves them to `allocate_kv` and the lanes' tables to
        the caller. kv_dtype: the paged caches' data type, as `kv_dtypes` reads it;
        draft_kv_dtype: that of the MTP layer's, `kv_dtype` by default. The drafts only decide
        how many tokens a step keeps, so a coarser draft cache costs speed, not accuracy.
        idx_dtype: the QSA indexer caches' type, "bf16" or "bfp8"."""
        self.mesh = mesh
        raw = json.loads((snapshot / "config.json").read_bytes())["text_config"]
        self.cfg = cfg = Qwen4ExpTextConfig.from_dict(raw)
        self.weights = weights = Weights(snapshot)
        self.hidden = cfg.hidden_size
        self.vocab = cfg.vocab_size
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        loader = WeightLoader(mesh, cache_dir)
        self.place = place = Placement(mesh)
        self.ops = ops = Ops(place, cfg)
        ops.attention.kv_dtypes = kv_dtypes(kv_dtype)
        ops.attention.idx_dtype = DTYPES[idx_dtype]
        self.draft_kv_dtype = DTYPES[draft_kv_dtype or kv_dtype.partition("/")[0]]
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
        self.head = Head(place, loader, (table.shape[0], table.shape[1]), lambda: table)
        self.draft_head: Head | None = None
        if mtp:
            vocab = draft_vocab or self.vocab
            name = "lm_head_bfp4" + ("" if vocab == self.vocab else f"_{vocab}")
            self.draft_head = Head(
                place,
                loader,
                (vocab, table.shape[1]),
                lambda: table[:vocab],
                ttnn.bfloat4_b,
                name,
            )
        self.logit_buffers = {}  # by rows
        self.traces = {}  # by graph: (trace id, outputs)
        self.steps: dict[tuple[int, int], Step] = {}  # target steps by (lanes, rows)
        self.draft_steps: dict[DraftKey, Step] = {}
        self.lanes = Lanes(mesh, self.layers, self.drafter, lanes)
        self.inputs = inputs = StepInputs(
            mesh,
            cfg,
            snapshot,
            weights.tensor(PREFIX + "embed_tokens.weight"),
            self.lanes,
            self.ple_block,
            max_seq_len,
            block_size,
        )
        self.kv: list[KVCache | None] = []
        self.draft_kv: KVCache | None = None
        if kv_blocks is None:
            # paged ops need tables no wider than the caches
            self.allocate_kv(max(1 + lanes * inputs.seq_blocks, inputs.table_width))
            for b, lane in enumerate(self.lanes.lanes):
                first = 1 + b * inputs.seq_blocks
                lane.table = list(range(first, first + inputs.seq_blocks))
        elif kv_blocks:
            self.allocate_kv(kv_blocks)
        self.write_logits = False
        for b in range(lanes):
            self.lanes.reset(b)

    def allocate_kv(self, blocks: int):
        """Allocate the paged caches of every attention layer: `blocks` blocks each."""
        self.kv = [
            layer.new_kv(self.mesh, blocks, self.block_size) for layer in self.layers
        ]
        if self.drafter is not None:
            self.draft_kv = self.drafter.layer.new_kv(
                self.mesh, blocks, self.block_size, self.draft_kv_dtype
            )

    def kv_bytes_per_block(self) -> int:
        """DRAM per chip of one block of every paged cache."""
        ops = self.ops.attention
        target = sum(layer.self_attn is not None for layer in self.layers)
        layers = target + (self.drafter is not None)
        elements = ops.n_kv * self.block_size * ops.dim
        kv = target * sum(elements * KV_BYTES[d] // 1024 for d in ops.kv_dtypes)
        if self.drafter is not None:
            kv += 2 * elements * KV_BYTES[self.draft_kv_dtype] // 1024
        idx = TILE // 2 * ops.idx_dim  # half a tile row of the indexer cache
        return kv + layers * idx * KV_BYTES[ops.idx_dtype] // 1024

    def pass_dram(self) -> int:
        """The DRAM per chip that a prefill pass needs."""
        return PASS_DRAM + MARGIN_DRAM

    def spare_dram(self) -> int:
        """The DRAM per chip that snapshot buffers and the KV cache leave: the warm-up's tensors
        and `pass_dram`."""
        return WARMUP_DRAM + WARMUP_DRAM_PER_LANE * len(self.lanes) + self.pass_dram()

    def prefill_pass(
        self, rows: list[int], after: list[int] | None = None, lane: int = 0
    ):
        """Commit `rows`, the tokens of a lane from its position on, in one pass of TTNN ops on
        [*, T, *] rows; needs `keep` 0 (see `Lane.rewind`). With `after`, the token after each row,
        the drafter's KV cache covers the rows too."""
        s = self.lanes[lane]
        assert s.keep == 0
        x, batch = self.inputs.prefill(lane, rows)
        self.place.split_grid(False)
        y = w = None
        for number, (layer, state, kv) in enumerate(
            zip(self.layers, self.lanes.states[lane], self.kv, strict=True)
        ):
            with scope(f"layer {number}"):
                x, y, w = layer.prefill(x, y, w, batch, state, kv)
        if after is not None and self.drafter is not None:
            assert len(after) == len(rows)
            yw = ttnn.multiply(y, w)
            free(y, w)
            ttnn.add_(x, yw)
            yw.deallocate(True)
            embed = self.inputs.prefill_embeddings(after, x.shape[2])
            assert self.draft_kv is not None
            with scope("drafter"):
                self.drafter.prefill(x, embed, batch, self.draft_kv, lane)
            embed.deallocate(True)
        else:
            free(x, y, w)
        s.tokens.extend(rows)

    def _layers(
        self,
        first: int,
        end: int,
        step: Step,
        x: ttnn.Tensor,
        y: ttnn.Tensor | None = None,
        w: ttnn.Tensor | None = None,
    ):
        lanes = self.lanes.states[: step.lanes]
        for i in range(first, end):
            states = [s[i] for s in lanes]
            with scope(f"layer {i}"):
                x, y, w = self.layers[i].decode(x, y, w, step, states, self.kv[i])
        return x, y, w

    def forward_embed(self, step: Step):
        """The layers before the PLE layer, on the whole grid: returns the next (x, y, w)."""
        # the layers free their inputs; the step's input stays for the next run of a trace
        x = ttnn.clone(step.x, memory_config=ttnn.L1_MEMORY_CONFIG)
        return self._layers(0, self.ple_at, step, x)

    def forward_head(
        self, step: Step, x: ttnn.Tensor, y: ttnn.Tensor | None, w: ttnn.Tensor | None
    ):
        """The layers from the PLE layer to `split`, on the whole grid."""
        return self._layers(self.ple_at, self.split, step, x, y, w)

    def forward_tail(
        self,
        step: Step,
        x: ttnn.Tensor,
        y: ttnn.Tensor | None,
        w: ttnn.Tensor | None,
        logits: bool = False,
    ):
        """The other layers and the head, on the split grid next to the prefetcher."""
        rows = step.lanes * step.rows
        self.prefetcher.start(RING_SLOTS if rows <= 8 else WIDE_RING_SLOTS)
        x, y, w = self._layers(self.split, len(self.layers), step, x, y, w)
        self.prefetcher.stop()
        mixed, streams, _ = self.ops.hyper(x, self.final_hyper, y, w)
        free(x, y, w)
        # the drafter's steps keep a DRAM copy of the final mix, so that a lane the host verifies
        # gets its logits; one in L1 per graph would crowd the hub
        final = None
        if self.drafter is not None and not logits:
            final = row_tiles(
                self.mesh, mixed.shape[2], rows, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            copy_pages(self.place, mixed, final)
        with scope("head"):
            return streams, self._head(mixed, rows, logits), final

    def _head(self, mixed: ttnn.Tensor, rows: int, logits: bool) -> ttnn.Tensor:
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

    def full_logits(self, final: ttnn.Tensor, rows: int) -> torch.Tensor:
        """The logits [rows, vocab] of a step's kept final mix, by the head that writes them."""
        buffer = self.logit_buffers[rows]
        mixed = self.place.row_tiles(final.shape[2], rows)
        copy_pages(self.place, final, mixed)
        best = self.head.program(mixed, self.head.weight, buffer)
        mixed.deallocate(True)
        best.deallocate(True)
        return self.host_logits(buffer, rows)

    def host_logits(self, buffer: ttnn.Tensor, rows: int) -> torch.Tensor:
        out = ttnn.to_torch(
            buffer, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1)
        )
        return out.reshape(rows, -1).float()

    def draft_graph(self, streams: ttnn.Tensor | None, step: Step):
        """The drafter's device graph on the rows of the target streams, or with `streams` None on
        the lanes' last drafts."""
        assert self.drafter is not None
        assert self.draft_head is not None
        with scope("drafter"):
            mixed = self.drafter.forward(
                streams, step, self.draft_kv, streams is not None
            )
        assert self.draft_head.top is not None
        with scope("draft head"):
            lists = self.draft_head.top(mixed, self.draft_head.weight)
            mixed.deallocate(True)
        return lists

    def prepare(
        self,
        target: Sequence[int] = STEP_ROWS,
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
        configs = step_configs(len(self.lanes), depth, target)
        if depth:
            assert self.drafter is not None
        self.steps = {c: self.inputs.new_step(*c) for c in configs}
        self.draft_steps = self._draft_steps(configs, depth)
        self.lanes.allocate_snapshots(snapshots, self.spare_dram())
        self._allocate_indexer_inputs()
        for step in self.steps.values():  # valid inputs to compile with
            self.inputs.load_step(step)
        for step in self.draft_steps.values():
            self.inputs.load_step(step, target=False)
        for lanes, rows in configs:
            n = lanes * rows
            self.logit_buffers.setdefault(n, self.head.program.allocate_logits(n))
            if self.ple_block is not None:
                self.ple_block._taps(rows, lanes)  # noqa: SLF001 - its constant inputs

        def capture[Output](key: TraceKey, run: Callable[[], Output]):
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
                    self.full_logits(final, c[0] * c[1])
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
            self.lanes.reset(b)

    def compile_prefill(self):
        """Run a prefill pass of every size once, so that a request does not wait for the programs.
        A pass's attention grid holds T rows plus up to 63 earlier ones, in three sizes. Two of the
        leads are odd, so that the pass starts and ends inside a group of the indexer, as most do."""
        for rows in PREFILL_ROWS:
            for lead in (0, TILE // 2 + 1, TILE + TILE // 2 + 1):
                self.lanes.reset(0)
                self.lanes[0].tokens = array("i", [0]) * lead
                self.prefill_pass([0] * rows, [0] * rows if self.drafter else None)
        self.lanes.reset(0)
        if self.lanes.saved:  # the copies of a snapshot, which nobody restores
            self.lanes.snapshot(0, 0)
        if len(self.variants()) > 1:
            self._compile_sparse_prefill()
        ttnn.synchronize_device(self.mesh)

    def _compile_sparse_prefill(self):
        """Run one attention layer's sparse prefill at every pass size: the other layers share its
        programs. It writes junk K and V to lane 0's blocks, which a reset drops."""
        i, attention = next(
            (i, layer.self_attn)
            for i, layer in enumerate(self.layers)
            if layer.self_attn is not None
        )
        for rows in PREFILL_ROWS:
            first = DENSE_TOKENS + 1 - rows // 2
            if first + rows > self.max_seq_len + MARGIN - GRID:
                continue
            x = self.inputs.put(
                torch.zeros(1, 1, rows, self.hidden), ttnn.TILE_LAYOUT, ttnn.bfloat16
            )
            kv = self.kv[i]
            assert kv is not None
            out = attention.prefill(
                x,
                kv,
                self.inputs.prefill_rows(0, first, rows, rows),
                self.lanes.states[0][i][0],
            )
            free(out, x)
        self.lanes.reset(0)

    def _draft_steps(
        self, configs: list[tuple[int, int]], depth: int
    ) -> dict[DraftKey, Step]:
        """The drafter's steps: one per target step, and with chains one row per lane."""
        if not depth:
            return {}
        steps: dict[DraftKey, Step] = {c: self.inputs.new_step(*c) for c in configs}
        if depth > 1:
            for lanes in {c[0] for c in configs}:
                steps[lanes,] = self.inputs.new_step(lanes, 1)
        return steps

    def _allocate_indexer_inputs(self):
        """The indexer's constant and shared inputs of every step and of the sparse prefill."""
        attention = self.ops.attention
        for step in [*self.steps.values(), *self.draft_steps.values()]:
            attention.head_sums(step.lanes * step.rows)
            attention.index_queries(step.lanes * step.rows)
        if attention.idx_dtype != ttnn.bfloat16:
            attention.key_staging()

    def variants(self) -> list[bool]:
        """The graphs of a step: dense attention, and for longer contexts the indexer's selection."""
        return [False] + ([True] if self.max_seq_len > DENSE_TOKENS else [])

    def release_traces(self):
        for trace, _ in self.traces.values():
            ttnn.release_trace(self.mesh, trace)
        self.traces.clear()

    def launch(self, key: TraceKey):
        """Start the trace of a graph of `prepare`: returns its output."""
        trace, out = self.traces[key]
        ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
        return out

    def launch_target(
        self,
        config: tuple[int, int],
        ple: Callable[[], None] | None = None,
        sparse: bool = False,
    ):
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

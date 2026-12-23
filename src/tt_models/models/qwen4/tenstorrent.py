"""Qwen4-35B-A3B on an N300d as a vllm-tenstorrent model.

Every request runs in a lane (`--max-num-seqs` lanes): its GDN and PLE states live in the lane,
and its attention caches in vLLM's KV blocks, whose page tables the batch carries. A step runs the
decode rows of every lane at once (`Engine.run`); prompt chunks first run prefill passes in their
lane, one lane after the other, and their last tokens join the step. A step costs as much as its
highest lane, so the n running requests keep lanes 0 .. n - 1: when one ends below others, the
highest moves down.

vLLM's prefix cache hands a request the blocks of a cached prefix of its tokens, but the GDN and
PLE states of that prefix are not in blocks. The model keeps snapshots of lane states at block
boundaries: before the last token of the four latest prompts, rounded down to a block, and at
positions 1024, 2048, 4096, ... of a prompt, in free device slots or else in host memory. The
scheduler asks `reusable_prefix` how much of a prefix hit such a state covers and counts only that
much as computed, so it schedules the rest as ordinary prompt chunks.

With `--speculative-config '{"method":"mtp","num_speculative_tokens":N}'` (N = 1, 3 or 7) a step
verifies the last token and N drafts of the MTP layer per lane. The target head keeps each row's 64
largest logits, so the model samples requests with top-k up to 64 itself, by rejection sampling of
the drafts (`common/speculation.py`). The rows of other requests, such as those with logprobs, penalties or
structured output, run in a step of their own, which returns their logits to the backend's
sampler; `finish_speculative` then commits its tokens and drafts the next ones by the drafter's
argmax. Without MTP the model returns the logits of each sampled row, so every sampling option
works.
"""

import time
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Self

import torch
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from vllm.config import VllmConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheLayerConfig
from vllm_tenstorrent.model import (
    Batch,
    MeshSpec,
    SpecStepOutput,
    StepOutput,
    model_settings,
)

from tt_models.common.mesh import n300_spec
from tt_models.common.ops.sampling import MAX_TOP_K
from tt_models.common.speculation import Sampling
from tt_models.models.qwen4.checkpoint import cache_revision, snapshot_path
from tt_models.models.qwen4.engine import Engine, Entry
from tt_models.models.qwen4.lanes import Snapshot, dram_free
from tt_models.models.qwen4.model import Qwen4TT
from tt_models.models.qwen4.steps import LANE_COUNTS, STEP_ROWS, step_configs

# The traces of a target step config with its draft graphs take about 8 MiB at 128K (31 MiB for
# the 4 configs of one lane, 48 MiB for the 6 of four lanes); the rest of the region is lost to
# the KV cache, so it keeps only a small margin.
TRACE_BYTES_PER_CONFIG = 9_000_000
FIRST_SNAPSHOT = 1024  # then every power of two
PROMPT_ENDS = 4  # prompt-end snapshots kept
BLOCK_SIZE = 64
MAX_STEP_ROWS = 16  # rows of a step: the hyper-connection reducer's L1 limits it
# A prompt's last tokens that run in steps, beyond which a prefill pass runs the rest first. A pass
# costs about 190 ms up to 128 rows, five steps of 8 rows 130 ms; steps carry every lane at once,
# while passes of prompts that arrive together run one after the other.
TAIL_TOKENS = 40
# Prompt tokens of a request beyond which it saves its state at the block boundary before its last
# token, at the cost of a prefill pass that ends there; a shorter turn, such as an agent's, saves
# the state it starts from, which needs no pass: a pass of up to 128 rows costs about 200 ms.
SPLIT_TOKENS = 1024
KV_TOKENS_PER_LANE = 4096  # KV the snapshots must leave per lane, at least one context


@dataclass
class _Saved:
    snap: Snapshot
    end: bool  # the end of a prompt, or a power of two

    @property
    def length(self) -> int:
        return len(self.snap.tokens)


class Qwen4Config(BaseModel):
    """Qwen4's keys of vLLM's `additional_config["tenstorrent"]`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Most sequence states kept on the device for prefix reuse, 56 MB per chip each, besides one
    # per lane at its last block boundary. The model keeps fewer if the DRAM left after the
    # weights, lanes and a minimal KV cache does not hold them. None by default: the KV cache
    # gets the DRAM.
    snapshots: int = Field(default=0, ge=0)
    # Lanes whose block-boundary mark (see `Qwen4.marks`) stays in a device slot, 58 MiB per chip
    # each. The other lanes keep theirs in host memory, 112 MB each: saving one stalls the device
    # for about 20 ms, once every 64 tokens of a lane.
    device_marks: int = Field(default=1, ge=0)
    # Most sequence states kept in host memory besides those, 112 MB each. Saving one takes about
    # 1 ms and restoring one 9 ms, which beats computing a long prompt again.
    host_snapshots: int = Field(default=8, ge=0)
    # The paged K and V caches' data type, "bf16", "bfp8" or "bfp4", or K's and V's, such as
    # "bfp8/bfp4". BFP8 matches BF16's accuracy at half the memory. BFP4 values cost some
    # accuracy for 30% more tokens, and BFP4 keys cost twice as much again.
    kv_dtype: str = Field(
        default="bfp8", pattern=r"^(bf16|bfp8|bfp4)(/(bf16|bfp8|bfp4))?$"
    )
    # The MTP layer's K and V caches' data type, `kv_dtype` if None. It changes only how many
    # drafts a step keeps, never the output, and BFP4 keeps as many as BFP8.
    draft_kv_dtype: str | None = Field(default="bfp4", pattern=r"^(bf16|bfp8|bfp4)$")
    # The QSA indexer caches' data type, "bf16" or "bfp8"; BFP8 costs no measurable accuracy.
    idx_dtype: str = Field(default="bfp8", pattern=r"^(bf16|bfp8)$")
    # Log every step's lanes, tokens and time.
    timing: bool = False


def _sampling(batch: Batch, i: int) -> Sampling | None:
    """Row i's sampling parameters for the model's sampler, None for greedy."""
    d = batch.device_sampling
    if d is None or float(d.temperature[i]) <= 0:
        return None
    return Sampling(
        float(d.temperature[i]), int(d.top_k[i]), float(d.top_p[i]), int(d.seed[i])
    )


def _matches(prefix: array[int], tokens: torch.Tensor, limit: int) -> bool:
    """A slot may be reused immediately. Check the entire committed prefix, even on decode.

    The runner owns the int32 input for this call. Compare it in place before converting
    only the new tokens to Python integers.
    """
    n = len(prefix)
    return n <= limit and (
        not n or torch.equal(tokens[:n], torch.frombuffer(prefix, dtype=torch.int32))
    )


def _lanes_for(depth: int, seqs: int) -> bool:
    return seqs in LANE_COUNTS and seqs * (depth + 1) <= MAX_STEP_ROWS


class Qwen4:
    # with MTP: the requests the model samples itself; without, it returns logits
    max_device_top_k = MAX_TOP_K
    max_drafts = max(STEP_ROWS) - 1
    config_type: ClassVar[type[BaseModel]] = Qwen4Config

    def __init__(
        self,
        model: Qwen4TT,
        settings: Qwen4Config,
        depth: int,
        max_model_len: int,
    ) -> None:
        self.model = model
        self.engine = Engine(model)
        self.settings = settings
        self.depth = depth  # drafts per step, 0 without MTP
        self.max_model_len = max_model_len
        self.saved: list[_Saved] = []
        # Each lane's state at the last block boundary it crossed, in snapshot slot `lane`: vLLM's
        # prefix cache holds whole blocks, so the next turn of a conversation starts there.
        self.marks: dict[int, Snapshot] = {}
        self.mark_slots = 0  # the snapshot slots of the marks, the others hold `saved`
        self.lane_of: dict[int, int] = {}  # vLLM slot -> lane
        # vLLM slots whose prompt arrives in chunks, until its last chunk: the last chunk starts
        # one token short of a block boundary, which the drafter holds back
        self.chunked: set[int] = set()
        # batch row -> lane of the rows the host verifies, until `finish_speculative`
        self.held_rows: dict[int, int] = {}
        self.last_end = 0.0  # when the last step ended, for `_log`
        self.sampling: dict[
            int, Sampling | None
        ] = {}  # by lane, of the current step's rows

    # -- setup ---------------------------------------------------------------

    @classmethod
    def mesh_spec(cls, vllm_config: VllmConfig) -> MeshSpec:
        spec = vllm_config.speculative_config
        depth = spec.num_speculative_tokens if spec is not None else 0
        if depth + 1 not in STEP_ROWS:
            raise ValueError("Qwen4 MTP verifies 1, 3 or 7 drafts")
        seqs = vllm_config.scheduler_config.max_num_seqs
        if not _lanes_for(depth, seqs):
            raise ValueError(
                f"Qwen4 runs 1, 2, 4 or 8 sequences, at most {MAX_STEP_ROWS} rows per step "
                f"with {depth} drafts each"
            )
        if vllm_config.cache_config.block_size != BLOCK_SIZE:
            raise ValueError(f"Qwen4 needs --block-size {BLOCK_SIZE}")
        return n300_spec(TRACE_BYTES_PER_CONFIG * len(step_configs(seqs, depth)))

    @classmethod
    def load(cls, vllm_config: VllmConfig, mesh: Any) -> Self:
        cfg = vllm_config.model_config
        snapshot = snapshot_path(cfg)
        cache = Path("cache/qwen4") / cache_revision(snapshot)
        cache.mkdir(parents=True, exist_ok=True)
        spec = vllm_config.speculative_config
        depth = spec.num_speculative_tokens if spec is not None else 0
        lanes = vllm_config.scheduler_config.max_num_seqs
        logger.info(
            f"Qwen4 N300: loading {snapshot} for max_seq_len={cfg.max_model_len}, "
            f"{lanes} lanes, {depth} drafts"
        )
        settings = model_settings(vllm_config, Qwen4Config)
        model = Qwen4TT(
            mesh,
            snapshot,
            cache,
            max_seq_len=cfg.max_model_len,
            block_size=BLOCK_SIZE,
            mtp=depth > 0,
            lanes=lanes,
            kv_blocks=0,
            kv_dtype=settings.kv_dtype,
            draft_kv_dtype=settings.draft_kv_dtype,
            idx_dtype=settings.idx_dtype,
        )
        return cls(model, settings, depth, cfg.max_model_len)

    def _layers(self) -> list[str]:
        m = self.model
        names = [
            f"model.layers.{i}.self_attn"
            for i, layer in enumerate(m.layers)
            if layer.self_attn is not None
        ]
        return names + (["mtp.layers.0.self_attn"] if m.drafter is not None else [])

    def kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        m = self.model
        ops = m.ops.attention
        # one KV head of every attention layer per chip
        spec = AttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=ops.n_kv,
            head_size=ops.dim,
            dtype=torch.bfloat16,
        )
        return {
            name: FullAttentionManager.layer_config(spec) for name in self._layers()
        }

    def kv_cache_memory(self) -> int:
        """Allocate the snapshot buffers that leave a minimal KV cache, then offer the rest."""
        m = self.model
        lanes = len(m.lanes)
        # a lane's page table spans `table_width` blocks, which the caches must hold
        blocks = max(m.inputs.table_width, -(-lanes * KV_TOKENS_PER_LANE // BLOCK_SIZE))
        kv_min = blocks * m.kv_bytes_per_block()
        marks = min(lanes, self.settings.device_marks)
        spare = m.spare_dram()
        m.lanes.allocate_snapshots(marks + self.settings.snapshots, spare + kv_min)
        self.mark_slots = min(marks, len(m.lanes.saved))
        free = dram_free(m.mesh) - spare
        logger.info(
            f"Qwen4 N300: {len(m.lanes.saved)} snapshot buffers, {free / 2**20:.0f} MiB for KV"
        )
        # vLLM sizes blocks by the BF16 spec of `kv_cache_layer_configs`
        bf16_block = 2 * BLOCK_SIZE * m.ops.attention.n_kv * m.ops.attention.dim * 2
        bf16_block *= len(self._layers())
        return max(free, 0) * bf16_block // m.kv_bytes_per_block()

    def init_kv_cache(self, config: KVCacheConfig) -> None:
        self.model.allocate_kv(config.num_blocks)

    def warmup(self) -> None:
        t0 = time.perf_counter()
        self.model.compile_prefill()
        self.model.prepare(depth=self.depth, write_logits=not self.depth)
        free, need = dram_free(self.model.mesh), self.model.pass_dram()
        if free < need:
            logger.warning(
                f"Qwen4 N300: {free / 2**20:.0f} MiB free after the warm-up, but a prefill pass "
                f"needs {need / 2**20:.0f} MiB"
            )
        logger.info(
            f"Qwen4 N300: traces of {sorted(self.model.steps)} in "
            f"{time.perf_counter() - t0:.0f} s, {free / 2**20:.0f} MiB free for a prefill pass"
        )

    def close(self) -> None:
        self.model.release_traces()

    # -- sequence state ------------------------------------------------------

    def _longest(
        self, tokens: torch.Tensor, limit: int, first: int = 0
    ) -> tuple[int, int | Snapshot | None]:
        """The longest prefix of `tokens` of at most `limit` tokens whose state the model has: its
        length, and the lane or the snapshot that holds it. Of equal ones, lane `first` wins."""
        lanes = self.model.lanes
        order = sorted(range(len(lanes)), key=lambda b: b != first)
        states: list[tuple[array[int], int | Snapshot]]
        states = [(lanes[b].tokens, b) for b in order]
        snaps = [x.snap for x in self.saved] + list(self.marks.values())
        states += [(snap.tokens, snap) for snap in snaps]
        for held, state in sorted(states, key=lambda x: len(x[0]), reverse=True):
            if len(held) and _matches(held, tokens, limit):
                return len(held), state
        return 0, None

    def reusable_prefix(self, tokens: Sequence[int], limit: int) -> int:
        """How many of the `limit` tokens of a prefix cache hit the model can continue from. The
        scheduler counts only those as computed (`PrefixBound` in vllm-tenstorrent)."""
        row = torch.frombuffer(array("i", tokens[:limit]), dtype=torch.int32)
        n, _ = self._longest(row, limit)
        # an unsampled chunk leaves its last token for the next one (see `_rows`)
        return limit if n == limit - 1 else n

    def _resume(self, lane: int, tokens: torch.Tensor, limit: int) -> None:
        """Make the lane hold the longest committed prefix of `tokens` of at most `limit` tokens,
        whose attention caches vLLM's blocks hold: its own sequence, another lane's, a snapshot,
        or none."""
        lanes = self.model.lanes
        own = lanes[lane].tokens
        if len(own) == limit and _matches(own, tokens, limit):  # a decode row
            return
        _, state = self._longest(tokens, limit, first=lane)
        if state is None:
            lanes.reset(lane)
        elif isinstance(state, Snapshot):
            lanes.restore(state, lane)
        elif state != lane:
            lanes.move(state, lane)

    def _save(self, lane: int, end: bool) -> None:
        m = self.model
        # the device slots that no mark holds, then host memory
        capacity = len(m.lanes.saved) - self.mark_slots + self.settings.host_snapshots
        if capacity <= 0:
            return
        length = m.lanes[lane].position
        tokens = m.lanes[lane].tokens
        live = self.saved
        if any(s.length == length and s.snap.tokens == tokens for s in live):
            return
        ends = [s for s in live if s.end]
        if end and len(ends) >= PROMPT_ENDS:
            self._drop(ends[0])
        elif len(live) == capacity:
            # Full: drop the oldest prompt end, or the deepest snapshot.
            if not ends and not end:
                return
            self._drop(ends[0] if ends else max(live, key=lambda s: s.length))
        if len(live) == capacity:
            return
        free = set(range(self.mark_slots, len(m.lanes.saved))) - {
            s.snap.slot for s in live
        }
        slot = min(free) if free else None
        live.append(_Saved(m.lanes.snapshot(slot, lane), end))

    def _drop(self, saved: _Saved) -> None:
        self.saved.remove(saved)
        self.model.lanes.release(saved.snap)

    def _prefill(self, lane: int, tokens: list[int], stop: int, depth: int):
        """`Engine.prefill` of a lane with a snapshot at every power of two from `FIRST_SNAPSHOT`."""
        m = self.model
        s = m.lanes[lane]
        out = None
        while s.position < stop:
            mark = max(FIRST_SNAPSHOT, 1 << s.position.bit_length())
            out = self.engine.prefill(tokens, min(stop, mark), depth, lane)
            if s.position == mark:
                self._save(lane, end=False)
        return out

    def _assign(self, rows: dict[int, tuple[torch.Tensor, int]]) -> dict[int, int]:
        """Give the batch's n slots lanes 0 .. n - 1. rows: per slot its tokens and how many of
        them vLLM has computed. A slot keeps its lane; a new one takes the free lane whose sequence
        it continues, as the next turn of a conversation does, or else a free one. Lanes from n
        on move down."""
        m = self.model
        n = len(rows)
        lane_of = {s: b for s, b in self.lane_of.items() if s in rows}
        for s in sorted(rows.keys() - lane_of.keys()):
            free = [b for b in range(len(m.lanes)) if b not in lane_of.values()]
            best = max(free, key=lambda b: self._held(b, *rows[s]))
            if self._held(best, *rows[s]):
                lane_of[s] = best
        free = sorted(set(range(n)) - set(lane_of.values()))
        for s in sorted(rows.keys() - lane_of.keys()):
            lane_of[s] = free.pop(0)
        for s, b in sorted(lane_of.items(), key=lambda x: -x[1]):
            if b >= n:
                lane_of[s] = free.pop(0)
                m.lanes.move(b, lane_of[s])
        self.lane_of = lane_of
        self.chunked &= rows.keys()  # a request that left, mid prompt
        return lane_of

    def _held(self, lane: int, tokens: torch.Tensor, computed: int) -> int:
        """The tokens of a request that a lane holds: all of its sequence, if the request starts
        with it and vLLM has computed that far, else none."""
        best = 0
        mark = self.marks.get(lane)
        for t in [self.model.lanes[lane].tokens] + ([mark.tokens] if mark else []):
            if best < len(t) and _matches(t, tokens, computed):
                best = len(t)
        return best

    def _run(
        self, step: dict[int, Entry], depth: int = 0, host: frozenset[int] = frozenset()
    ) -> dict[int, tuple[list[int], list[int]]]:
        """`Engine.run`, then mark the lanes that crossed a block boundary (see `marks`)."""
        m = self.model
        before = {b: m.lanes[b].position for b in step}
        out = self.engine.run(step, depth, host)
        self._mark(before)
        return out

    def _mark(self, before: dict[int, int]) -> None:
        """Mark the lanes that crossed a block boundary since they stood at `before`."""
        m = self.model
        for b, first in before.items():
            s = m.lanes[b]
            end = s.position // BLOCK_SIZE * BLOCK_SIZE
            # the step's rows are not folded in yet: dropping some gives the state at `end`
            if first < end:
                old = self.marks.pop(b, None)
                if old is not None:
                    m.lanes.release(old)  # its host buffers take the new one
                snap = m.lanes.snapshot(b if b < self.mark_slots else None, b)
                cut = s.position - end
                snap.tokens, snap.keep = snap.tokens[:end], snap.keep - cut
                self.marks[b] = snap

    def _log(self, batch: Batch, t0: float) -> None:
        if self.settings.timing:
            rows = ", ".join(
                f"{int(b)}:{int(s)}..{int(e)}"
                for b, s, e in zip(batch.slots, batch.starts, batch.ends, strict=True)
            )
            end = time.perf_counter()
            # the host time since the last step: the engine's and the runner's
            gap = (t0 - self.last_end) * 1e3 if self.last_end else 0.0
            self.last_end = end
            logger.info(
                f"Qwen4 step: lanes {rows}, {(end - t0) * 1e3:.1f} ms, after {gap:.1f} ms"
            )

    # -- execution -----------------------------------------------------------

    def _rows(self, batch: Batch, draft_tokens: list[list[int]] | None):
        """Bring every row's lane to the start of the row's last tokens, and return the entries
        of the first step and the rest of each prompt row: {lane: (row, tokens, stop, sample)}."""
        m = self.model
        lane_of = self._assign(
            {
                int(batch.slots[i]): (
                    batch.tokens[i],
                    int(batch.starts[i]),
                )
                for i in range(batch.num_rows)
            }
        )
        width = max(self.engine.widths(max(lane_of.values())))
        entries: dict[int, Entry] = {}
        prompts = {}
        bs = BLOCK_SIZE
        # Every lane first: running a prompt changes the states that `reusable_prefix` counted on.
        for i in range(batch.num_rows):
            end = int(batch.ends[i])
            drafts = len(draft_tokens[i]) if draft_tokens else 0
            # the token before the drafts always runs
            limit = min(int(batch.starts[i]), end - drafts - 1)
            self._resume(lane_of[int(batch.slots[i])], batch.tokens[i][:end], limit)
        for i in range(batch.num_rows):
            slot = int(batch.slots[i])
            lane = lane_of[slot]
            end = int(batch.ends[i])
            row = batch.tokens[i][:end]
            table = batch.page_tables[0, i]
            m.lanes[lane].table = table[: -(-end // bs) + 1].tolist()
            drafts = draft_tokens[i] if draft_tokens else []
            self.sampling[lane] = _sampling(batch, i)
            if drafts:
                last = end - len(drafts) - 1  # the token the drafts follow
                if m.lanes[lane].position < last:
                    self._prefill(
                        lane, row[: last + 1].tolist(), last, min(self.depth, 1)
                    )
                entries[lane] = Entry(
                    row[last:].tolist(), verify=True, sampling=self.sampling[lane]
                )
                continue
            sample = bool(batch.sample[i])
            # The drafter reads each token with the next one, so an unsampled chunk leaves its last
            # token for the next chunk.
            stop = end if sample or not self.depth else end - 1
            tokens = row.tolist()
            s = m.lanes[lane]
            if not sample:
                self.chunked.add(slot)
            elif slot in self.chunked or stop - s.position > SPLIT_TOKENS:
                self.chunked.discard(slot)
                # a snapshot at the last block boundary before the prompt's last token, which
                # splits a pass
                boundary = (stop - 1) // bs * bs
                if boundary > s.position:
                    self._prefill(lane, tokens, boundary, min(self.depth, 1))
                    self._save(lane, end=True)
            elif s.position > 0 and s.position % bs == 0:
                # a short turn keeps the state it starts from instead
                self._save(lane, end=True)
            # the bulk in passes, the last tokens in the steps of every lane
            if stop - s.position > max(TAIL_TOKENS, width):
                self._prefill(lane, tokens, stop - width, min(self.depth, 1))
            prompts[lane] = (i, tokens, stop, sample)
        return entries, prompts

    def _steps(
        self,
        entries: dict[int, Entry],
        prompts: dict[int, tuple[int, list[int], int, bool]],
        depth: int,
        host: frozenset[int] = frozenset(),
    ):
        """Run the steps of the rows: the first carries the verified rows, and every step up to
        `width` tokens of each prompt. The rows that the host samples, of the lanes in `host`, run
        in a last step of their own, whose lanes wait for `finish_speculative`. Returns each other
        lane's result of its last step."""
        m = self.model
        results = {}
        last = {b: e for b, e in entries.items() if b in host}
        entries = {b: e for b, e in entries.items() if b not in host}
        first = True
        while first or prompts:
            step = dict(entries) if first else {}
            first = False
            width = max(self.engine.widths(max([*prompts, *step], default=0)))
            for lane, (_, tokens, stop, _) in list(prompts.items()):
                s = m.lanes[lane]
                if s.position >= stop:
                    del prompts[lane]
                    continue
                end = min(stop, s.position + width)
                nxt = tokens[end] if end < len(tokens) else None
                if nxt is None and lane in host:
                    last[lane] = Entry(tokens[s.position : end])
                    del prompts[lane]
                    continue
                step[lane] = Entry(
                    tokens[s.position : end],
                    next_token=nxt,
                    sampling=self.sampling.get(lane) if nxt is None else None,
                )
            if not step:
                break
            # a lane that chunks to the end of a known prompt keeps the last row's token for the
            # next chunk, so only sampled rows draft
            out = self._run(step, depth)
            results.update(out)
            for lane in list(prompts):
                if m.lanes[lane].position >= prompts[lane][2]:
                    del prompts[lane]
        if last:
            self._run(last, depth, frozenset(last))
        return results

    def execute(self, batch: Batch) -> StepOutput:
        """Commit every row's tokens; return the last one's logits for each sampled row."""
        t0 = time.perf_counter()
        _, prompts = self._rows(batch, None)
        rows = {lane: i for lane, (i, *_) in prompts.items()}
        sampled = [lane for lane, (_, _, _, sample) in prompts.items() if sample]
        last = {}
        m = self.model
        # each step's logits buffer serves only that step: read the sampled lanes' rows after the
        # step that commits their last token
        while prompts:
            step: dict[int, Entry] = {}
            ends: list[int] = []
            width = max(self.engine.widths(max(prompts)))
            for lane, (_, tokens, stop, _) in list(prompts.items()):
                s = m.lanes[lane]
                end = min(stop, s.position + width)
                step[lane] = Entry(tokens[s.position : end])
                if end == stop:
                    ends.append(lane)
                    del prompts[lane]
            self._run(step)
            for lane in ends:
                if lane in sampled:
                    last[lane] = self.engine.logits(lane)[-1:]
        self._log(batch, t0)
        order = sorted(last, key=lambda lane: rows[lane])
        if not order:
            return StepOutput([], None)
        return StepOutput([rows[b] for b in order], torch.cat([last[b] for b in order]))

    def execute_speculative(
        self, batch: Batch, draft_tokens: list[list[int]]
    ) -> SpecStepOutput:
        """Verify the drafts of the decode rows and commit the prompt chunks, in steps of every
        lane; draft the next tokens of the sampled rows."""
        t0 = time.perf_counter()
        entries, prompts = self._rows(batch, draft_tokens)
        rows = {self.lane_of[int(b)]: i for i, b in enumerate(batch.slots)}
        host = frozenset(
            self.lane_of[int(b)]
            for b, on in zip(batch.slots, batch.host_logits, strict=True)
            if on
        )
        sampled = {lane for lane, p in prompts.items() if p[3]} | set(entries)
        results = self._steps(entries, prompts, self.depth, host)
        got: list[list[int]] = [[] for _ in range(batch.num_rows)]
        nxt: list[list[int]] = [[] for _ in range(batch.num_rows)]
        for lane in sampled - host:
            tokens, drafts = results[lane]
            i = rows[lane]
            got[i] = tokens if lane in entries else tokens[-1:]
            nxt[i] = drafts
        held = sorted(self.engine.host_rows, key=lambda lane: rows[lane])
        self.held_rows = {rows[lane]: lane for lane in held}
        self._log(batch, t0)
        return SpecStepOutput(
            got,
            nxt,
            [rows[lane] for lane in held],
            [self.engine.host_rows[lane] for lane in held],
        )

    def finish_speculative(
        self, rows: list[int], tokens: list[list[int]]
    ) -> list[list[int]]:
        """Commit the tokens the host sampled for the rows of the last step it verifies, and
        return their next drafts."""
        m = self.model
        lanes = [self.held_rows[i] for i in rows]
        before = {b: m.lanes[b].position for b in lanes}
        drafts = self.engine.finish(dict(zip(lanes, tokens, strict=True)), self.depth)
        self._mark(before)
        self.held_rows = {}
        return [drafts[b] for b in lanes]

"""Qwen4-35B-A3B on an N300d as a vllm-tenstorrent model.

The device decoder (`Qwen4TT`) holds one sequence: its attention caches, GDN and PLE states live on
the device, so vLLM serves one request at a time (`--max-num-seqs 1`). The model owns its KV pages;
the spec it declares only reserves one sequence of `max_model_len` tokens in vLLM's accounting.

A request continues the device's sequence when its tokens start with the committed ones, as the
next turn of a conversation does. Otherwise the model restores the longest snapshot whose tokens
start the request, or starts over. It saves snapshots before the last token of the last two
prompts, for a repeated prompt or a next turn that rewrites the last answer, and at positions 1024,
2048, 4096, ... of a prompt, so conversations that share a system prompt reuse most of it. A snapshot lives while the attention
caches hold its tokens, so all of them lie on the device's sequence.

With `--speculative-config '{"method":"mtp","num_speculative_tokens":N}'` (N = 1, 3 or 7) a step
verifies the last token and N drafts of the MTP layer, greedily. Without it the model returns the
logits of each sampled row to the backend's sampler, so every sampling option works.
"""

import time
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

from tt_models.common.mesh import KERNEL_CONFIG
from tt_models.models.qwen4.checkpoint import cache_revision, snapshot_path
from tt_models.models.qwen4.model import STEP_ROWS, Qwen4TT, Snapshot

TRACE_REGION_BYTES = 400_000_000
FIRST_SNAPSHOT = 1024  # then every power of two
PROMPT_ENDS = 2  # prompt-end snapshots kept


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

    # Most sequence states kept on the device for prefix reuse, 84 MB per chip each. The model
    # keeps fewer if the DRAM left after the weights and caches does not hold them.
    snapshots: int = Field(default=8, ge=0)
    # Log every step's tokens and time.
    timing: bool = False


class Qwen4:
    max_device_top_k = 0
    max_drafts = max(STEP_ROWS) - 1
    config_type: ClassVar[type[BaseModel]] = Qwen4Config

    def __init__(
        self, model: Qwen4TT, settings: Qwen4Config, depth: int, block_size: int
    ) -> None:
        self.model = model
        self.settings = settings
        self.depth = depth  # drafts per step, 0 without MTP
        self.block_size = block_size
        self.saved: list[_Saved] = []

    # -- setup ---------------------------------------------------------------

    @classmethod
    def mesh_spec(cls, vllm_config: VllmConfig) -> MeshSpec:
        import ttnn

        spec = vllm_config.speculative_config
        if spec is not None and spec.num_speculative_tokens + 1 not in STEP_ROWS:
            raise ValueError("Qwen4 MTP verifies 1, 3 or 7 drafts")
        if vllm_config.scheduler_config.max_num_seqs != 1:
            raise ValueError("Qwen4 runs with --max-num-seqs 1")
        return MeshSpec(
            shape=(1, 2),
            fabric="FABRIC_1D",
            trace_region_size=TRACE_REGION_BYTES,
            worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size()
            - KERNEL_CONFIG,
        )

    @classmethod
    def load(cls, vllm_config: VllmConfig, mesh: Any) -> Self:
        cfg = vllm_config.model_config
        snapshot = snapshot_path(cfg)
        cache = Path("cache/qwen4") / cache_revision(snapshot)
        cache.mkdir(parents=True, exist_ok=True)
        spec = vllm_config.speculative_config
        depth = spec.num_speculative_tokens if spec is not None else 0
        logger.info(
            f"Qwen4 N300: loading {snapshot} for max_seq_len={cfg.max_model_len}, "
            f"{depth} drafts"
        )
        model = Qwen4TT(
            mesh, snapshot, cache, max_seq_len=cfg.max_model_len, mtp=depth > 0
        )
        settings = model_settings(vllm_config, Qwen4Config)
        return cls(model, settings, depth, vllm_config.cache_config.block_size)

    def _spec(self) -> AttentionSpec:
        return AttentionSpec(
            block_size=self.block_size,
            num_kv_heads=1,
            head_size=self.model.cfg.head_dim,
            dtype=torch.bfloat16,
        )

    def kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        # The model holds its own caches; this reserves one sequence in vLLM's accounting.
        return {"decoder": FullAttentionManager.layer_config(self._spec())}

    def kv_cache_memory(self) -> int:
        blocks = -(-self.model.max_seq_len // self.block_size)
        return (blocks + 1) * self._spec().page_size_bytes

    def init_kv_cache(self, config: KVCacheConfig) -> None:
        del config

    def warmup(self) -> None:
        t0 = time.perf_counter()
        self.model.compile_prefill()
        self.model.prepare(
            depth=self.depth,
            write_logits=not self.depth,
            snapshots=self.settings.snapshots,
        )
        logger.info(
            f"Qwen4 N300: traces in {time.perf_counter() - t0:.0f} s, "
            f"{len(self.model.saved)} snapshot buffers"
        )

    def close(self) -> None:
        self.model.release_traces()

    # -- sequence state ------------------------------------------------------

    def _resume(self, tokens: list[int]) -> None:
        """Continue a committed prefix of `tokens`: the device's sequence, a snapshot, or none."""
        m = self.model
        n = len(m.tokens)
        if n <= len(tokens) and tokens[:n] == m.tokens:
            return
        for saved in sorted(self.saved, key=lambda s: s.length, reverse=True):
            n = saved.length
            if n <= len(tokens) and tokens[:n] == saved.snap.tokens:
                if m.restore(saved.snap):
                    return
                self.saved.remove(saved)
        m.reset()

    def _save(self, end: bool) -> None:
        m = self.model
        live = [s for s in self.saved if m.written[: s.length] == s.snap.tokens]
        self.saved = live
        if any(s.length == len(m.tokens) for s in live):
            return
        ends = [s for s in live if s.end]
        if end and len(ends) >= PROMPT_ENDS:
            live.remove(ends[0])
        elif len(live) == len(m.saved):
            # Full: drop the oldest prompt end, or the deepest snapshot.
            if not ends and not end:
                return
            live.remove(ends[0] if ends else max(live, key=lambda s: s.length))
        if len(live) == len(m.saved):
            return
        slot = min(set(range(len(m.saved))) - {s.snap.slot for s in live})
        live.append(_Saved(m.snapshot(slot), end))

    def _prefill(self, tokens: list[int], stop: int, depth: int):
        """`Qwen4TT.prefill` with a snapshot at every power of two from `FIRST_SNAPSHOT`."""
        m = self.model
        out = None
        while m.position < stop:
            mark = max(FIRST_SNAPSHOT, 1 << m.position.bit_length())
            out = m.prefill(tokens, min(stop, mark), depth)
            if m.position == mark:
                self._save(end=False)
        return out

    def _commit(self, tokens: list[int], stop: int, depth: int, sample: bool):
        """`_prefill`; a sampled prompt saves a snapshot before its last token, which a repeated
        prompt or a next turn continues from."""
        if sample and stop - self.model.position > 1:
            self._prefill(tokens, stop - 1, depth)
            self._save(end=True)
        return self._prefill(tokens, stop, depth)

    def _log(self, start: int, end: int, t0: float) -> None:
        if self.settings.timing:
            logger.info(
                f"Qwen4 step: positions {start}..{end}, device at {self.model.position}, "
                f"{(time.perf_counter() - t0) * 1e3:.1f} ms"
            )

    # -- execution -----------------------------------------------------------

    def execute(self, batch: Batch) -> StepOutput:
        """Commit the row's tokens; return the last one's logits if the row samples."""
        t0 = time.perf_counter()
        start, end = int(batch.starts[0]), int(batch.ends[0])
        tokens = batch.tokens[0][:end].tolist()
        sample = bool(batch.sample[0])
        # A sampled row needs the logits of its last token, so the device must run it.
        self._resume(tokens[: end - 1] if sample else tokens)
        self._commit(tokens, end, 0, sample)
        self._log(start, end, t0)
        if not sample:
            return StepOutput([], None)
        return StepOutput([0], self.model.logits()[-1:])

    def execute_speculative(
        self, batch: Batch, draft_tokens: list[list[int]]
    ) -> SpecStepOutput:
        """Verify the drafts of a decode row, or commit a prompt chunk; draft the next tokens."""
        t0 = time.perf_counter()
        start, end = int(batch.starts[0]), int(batch.ends[0])
        tokens = batch.tokens[0][:end].tolist()
        drafts = draft_tokens[0]
        m = self.model
        if drafts:
            last = end - len(drafts) - 1  # the position of the token the drafts follow
            self._resume(tokens[:last])
            self._prefill(tokens[: last + 1], last, 1)
            got, nxt = m.advance(tokens[last:end], verify=True, depth=self.depth)
            self._log(start, end, t0)
            return SpecStepOutput([got], [nxt])
        sample = bool(batch.sample[0])
        # The drafter reads each token with the next one, so an unsampled chunk leaves its last
        # token for the next chunk.
        stop = end if sample else end - 1
        self._resume(tokens[: end - 1])
        out = self._commit(tokens, stop, self.depth if sample else 1, sample)
        self._log(start, end, t0)
        if not sample:
            return SpecStepOutput([[]], [[]])
        assert out is not None
        got, nxt = out
        return SpecStepOutput([got[-1:]], [nxt])

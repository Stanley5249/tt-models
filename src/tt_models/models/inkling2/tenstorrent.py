"""Inkling 2 Mini on an N300 as a vllm-tenstorrent model.

vLLM pages the keys and values of all visits and of the drafter through its hybrid KV cache manager, in blocks of 64
positions (`cache.py`). A vLLM slot is a lane of the engine (`engine.py`), which also holds what vLLM does not page: the
inputs of the convolutions. vLLM may only reuse a prefix at the end of which the engine has a snapshot of those, so
the backend asks `reusable_prefix` before it accepts a prefix cache hit.

With `--speculative-config '{"method":"dspark","num_speculative_tokens":7}'` the model drafts with its own block
drafter. It samples requests with a top-k up to 64 itself, by rejection sampling of the drafts
(`common/speculation.py`). Other requests, such as those with logprobs, penalties or structured output, get their logits.
"""

import time
from collections.abc import Sequence
from typing import Any, ClassVar, Self

import numpy as np
import torch
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from vllm.config import VllmConfig
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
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
from tt_models.models.inkling2.cache import members
from tt_models.models.inkling2.checkpoint import Checkpoint
from tt_models.models.inkling2.draft_reference import DRAFTS
from tt_models.models.inkling2.engine import Engine, Result, Row
from tt_models.models.inkling2.model import Inkling2
from tt_models.models.inkling2.ops.attend import BLOCK

BFP8_BYTES = 1088 / 1024  # per value
TRACE_REGION_BYTES = 180_000_000
MAX_LANES = 16


class Inkling2Config(BaseModel):
    """Inkling's keys of vLLM's `additional_config["tenstorrent"]`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Snapshots of convolution inputs for prefix reuse, 2.2 MB per chip each. A prompt fills one per 512 tokens.
    snapshots: int = Field(default=128, ge=1)
    # DRAM per chip that the KV cache leaves for the tensors of a pass and the inputs and outputs of the steps.
    spare_mib: int = Field(default=400, gt=0)
    # Log the rows and the time of every step.
    timing: bool = False


class Inkling2Served:
    """The model as the backend drives it."""

    max_device_top_k = MAX_TOP_K
    max_drafts: ClassVar[int] = DRAFTS
    config_type: ClassVar[type[BaseModel]] = Inkling2Config

    def __init__(self, model: Inkling2, settings: Inkling2Config) -> None:
        """Wait for `init_kv_cache`, which the engine needs."""
        self.model, self.settings = model, settings
        self.engine: Engine | None = None
        self.held: dict[int, Row] = {}  # batch row -> rows that the caller samples

    # -- setup ---------------------------------------------------------------------

    @classmethod
    def mesh_spec(cls, vllm_config: VllmConfig) -> MeshSpec:
        """Open both chips."""
        seqs = vllm_config.scheduler_config.max_num_seqs
        if seqs > MAX_LANES:
            raise ValueError(f"Inkling 2 Mini runs at most {MAX_LANES} sequences")
        if vllm_config.cache_config.block_size != BLOCK:
            raise ValueError(f"Inkling 2 Mini needs --block-size {BLOCK}")
        return n300_spec(TRACE_REGION_BYTES)

    @classmethod
    def load(cls, vllm_config: VllmConfig, mesh: Any) -> Self:
        """Load the weights."""
        config = vllm_config.model_config
        settings = model_settings(vllm_config, Inkling2Config)
        ckpt = Checkpoint(config.model)
        lanes = vllm_config.scheduler_config.max_num_seqs
        drafter = vllm_config.speculative_config is not None
        logger.info(
            f"Inkling 2 Mini: loading {ckpt.root} for {lanes} sequences of "
            f"{config.max_model_len} tokens, {'with' if drafter else 'without'} drafts"
        )
        model = Inkling2(
            mesh,
            ckpt,
            lanes=lanes,
            max_tokens=config.max_model_len,
            snapshots=settings.snapshots,
            drafter=drafter,
        )
        return cls(model, settings)

    def kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        """One spec per visit and drafter layer. Heads are per chip."""
        cfg, m = self.model.cfg, self.model
        spec = AttentionSpec(
            block_size=BLOCK,
            num_kv_heads=cfg.num_key_value_heads // m.mesh.get_num_devices(),
            head_size=cfg.head_dim,
            dtype=torch.bfloat16,
        )
        # A local row reads the window before it, and the tile row that holds the window's first position.
        window = cfg.sliding_window_size + 1
        return {
            f"visits.{i}": SlidingWindowManager.layer_config(
                spec, sliding_window=window
            )
            if local
            else FullAttentionManager.layer_config(spec)
            for i, local in enumerate(m.locals)
        }

    def kv_cache_memory(self) -> int:
        """The DRAM that is left, in the bytes of the bfloat16 specs."""
        import ttnn

        view = ttnn.get_memory_view(self.model.mesh, ttnn.BufferType.DRAM)
        free = view.largest_contiguous_bytes_free_per_bank * view.num_banks
        pool = free - self.settings.spare_mib * 2**20
        logger.info(
            f"Inkling 2 Mini: {free / 2**20:.0f} MiB free per chip, {pool / 2**20:.0f} MiB for KV"
        )
        return int(max(pool, 0) * 2 / BFP8_BYTES)

    def init_kv_cache(self, config: KVCacheConfig) -> None:
        """Allocate the blocks that vLLM planned."""
        m = self.model
        pool = m.reserve(config.num_blocks)
        groups = {
            name: g
            for g, group in enumerate(config.kv_cache_groups)
            for name in group.kv_cache_specs
        }
        planned = [groups[f"visits.{i}"] for i in range(len(m.locals))]
        if planned != pool.group_of:
            raise ValueError(f"unexpected KV cache groups: {planned}")
        self.engine = Engine(m)
        logger.info(
            f"Inkling 2 Mini: {config.num_blocks} KV blocks of {BLOCK} tokens in "
            f"{pool.groups} groups over {members(m.locals)} buffer pairs"
        )

    def _engine(self) -> Engine:
        assert self.engine is not None, "init_kv_cache comes first"
        return self.engine

    def warmup(self) -> None:
        """Compile the passes and record the steps."""
        t0 = time.perf_counter()
        self._engine().warm_up()
        logger.info(f"Inkling 2 Mini: warm after {time.perf_counter() - t0:.0f} s")

    def close(self) -> None:
        """Free the traces."""
        if self.engine is not None:
            self.engine.close()

    def reusable_prefix(self, tokens: Sequence[int], limit: int) -> int:
        """The longest prefix of at most `limit` tokens whose cached blocks a request can use."""
        return self._engine().reusable(np.array(tokens[:limit], np.int32), limit)

    # -- execution -----------------------------------------------------------------

    def _sampling(self, batch: Batch, i: int) -> Sampling | None:
        d = batch.device_sampling
        if batch.host_logits[i] or d is None:
            return None
        return Sampling(
            float(d.temperature[i]), int(d.top_k[i]), float(d.top_p[i]), int(d.seed[i])
        )

    def _run(self, batch: Batch, drafts: list[list[int]]) -> dict[int, Result]:
        """Read every prompt chunk, then run one step for the rows that sample."""
        engine, pool = self._engine(), self.model.pool
        assert pool is not None
        t0 = time.perf_counter()
        for i, lane in enumerate(batch.slots.tolist()):
            pool.set(lane, batch.page_tables[:, i])
        sampled = np.flatnonzero(batch.sample).tolist()
        width = engine.width(len(sampled)) if sampled else 1
        rows: dict[int, Row] = {}
        passes = 0
        for i, lane in enumerate(batch.slots.tolist()):
            start, end = int(batch.starts[i]), int(batch.ends[i])
            tokens = batch.tokens[i][:end].numpy()
            known = end - len(drafts[i])
            engine.start(lane, tokens[:start])
            rest = tokens[start:known]
            # the last tokens of a prompt join the step
            cut = len(rest)
            if batch.sample[i]:
                cut = 0 if len(rest) <= width else len(rest) - 1
            if cut:
                engine.read(lane, rest[:cut])
                passes += cut
            if batch.sample[i]:
                kept = drafts[i][: width - (len(rest) - cut)]
                rows[i] = Row(
                    lane,
                    rest[cut:].tolist() + kept,
                    len(kept),
                    self._sampling(batch, i),
                )
        results: dict[int, Result] = {}
        t1 = time.perf_counter()
        if rows:
            results = dict(zip(rows, engine.step(list(rows.values())), strict=True))
        self.held = {i: row for i, row in rows.items() if row.sampling is None}
        if self.settings.timing:
            logger.info(
                f"Inkling step: {passes} prompt tokens {(t1 - t0) * 1e3:.1f} ms, "
                f"{len(rows)} lanes {(time.perf_counter() - t1) * 1e3:.1f} ms"
            )
        return results

    def execute(self, batch: Batch) -> StepOutput:
        """Run a step without drafts."""
        results = self._run(batch, [[] for _ in range(batch.num_rows)])
        logits = [self._pad(results[i].logits)[-1] for i in self.held]
        values = torch.full((batch.num_rows,), -1, dtype=torch.int32)
        for i, result in results.items():
            if result.tokens:
                values[i] = result.tokens[-1]
            else:
                self._engine().accept(self.held[i].lane, [0])
        sampled = len(results) > len(self.held)
        return StepOutput(
            list(self.held),
            torch.stack(logits) if logits else None,
            (lambda: values) if sampled else None,
        )

    def _pad(self, logits: torch.Tensor | None) -> torch.Tensor:
        """Logits of vLLM's vocabulary, which includes the padding."""
        assert logits is not None
        more = self.model.cfg.vocab_size - logits.shape[1]
        return torch.nn.functional.pad(logits, (0, more), value=-torch.inf)

    def execute_speculative(
        self, batch: Batch, drafts: list[list[int]]
    ) -> SpecStepOutput:
        """Verify the drafts of every row, and draft the next ones."""
        results = self._run(batch, drafts)
        tokens = [
            results[i].tokens if i in results else [] for i in range(batch.num_rows)
        ]
        lanes = batch.slots.tolist()
        new = self._engine().draft(
            {
                lanes[i]: (got[-1], self._sampling(batch, i))
                for i, got in enumerate(tokens)
                if got
            }
        )
        return SpecStepOutput(
            tokens,
            [new.get(lane, []) for lane in lanes],
            list(self.held),
            [self._pad(results[i].logits) for i in self.held],
        )

    def finish_speculative(
        self, rows: list[int], tokens: list[list[int]]
    ) -> list[list[int]]:
        """Keep what the caller sampled for the rows it got logits for, and draft after it."""
        lanes = [self.held[i].lane for i in rows]
        for lane, got in zip(lanes, tokens, strict=True):
            self._engine().accept(lane, got)
        new = self._engine().draft(
            {lane: (got[-1], None) for lane, got in zip(lanes, tokens, strict=True)}
        )
        self.held = {}
        return [new[lane] for lane in lanes]

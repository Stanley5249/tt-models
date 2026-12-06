"""Gemma 4 26B-A4B on an N300 as a vllm-tenstorrent model.

vLLM pages all 30 layers through its hybrid KV-cache manager: the sliding
layers as SlidingWindowSpec in 64-token blocks, the global ones as
FullAttentionSpec in 128-token blocks, so every block holds the same bytes
(layout in kv_cache.py). The model keeps no per-request state, so prefix
caching, chunked prefill, preemption and row moves need no hooks.

A step runs its multi-token rows as prefill passes and its one-token rows as
one decode trace. The trace picks the tokens greedily or with temperature,
top-k and top-p, and writes them back into its own inputs, so the next step
replays without host input while its rows stay the same. Any other sampling
reads the logits to the host.
"""

import time
from dataclasses import dataclass
from typing import Any, ClassVar, Self

import numpy as np
import torch
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from vllm.config import VllmConfig
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheLayerConfig
from vllm_tenstorrent.model import Batch, MeshSpec, StepOutput, model_settings

from tt_models.common.mesh import KERNEL_CONFIG
from tt_models.models.gemma4.checkpoint import Checkpoint, attention_dims
from tt_models.models.gemma4.kv_cache import SLIDING, KvCache
from tt_models.models.gemma4.model import (
    GREEDY,
    LOGITS,
    PASS_TOKENS,
    PIECE_ROWS,
    SAMPLE,
    TILE,
    Decoder,
    Gemma4TT,
)
from tt_models.models.gemma4.ops.sampling import MAX_TOP_K

BFP8_BYTES = 1088 / 1024  # per value: BFP8 tiles carry one exponent per 16 values
# Three decode traces per batch size (greedy, sampled, full logits).
TRACE_REGION_BYTES = 80_000_000
# The sliding layers' block size; the global layers' blocks hold the same bytes.
BLOCK_SIZE = 64


class Gemma4Config(BaseModel):
    """Gemma 4's keys of vLLM's `additional_config["tenstorrent"]`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Device DRAM per chip for the shared KV pool; the rest of the 11.87 GiB
    # holds the weights, prefill activations, decode traces and their inputs.
    # 0.2 forces preemption in a test.
    kv_pool_gib: float = Field(default=2.0, gt=0)
    # Log every step's prefill and decode time.
    timing: bool = False


@dataclass
class _Decode:
    """The rows of the last decode step, to tell whether the next one can replay."""

    decoder: Decoder
    slots: list[int]
    positions: list[int]  # the position each row computes next
    kind: str


@dataclass
class _Tokens:
    """A decode step's tokens on their way to the host."""

    copy: Any  # host tensor, valid once the event completes
    event: Any
    decoder: Decoder
    values: torch.Tensor | None = None

    def read(self) -> torch.Tensor:
        import ttnn

        if self.values is None:
            ttnn.event_synchronize(self.event)
            self.values = self.decoder.tokens_from(self.copy)
        return self.values


class Gemma4:
    max_device_top_k = MAX_TOP_K
    config_type: ClassVar[type[BaseModel]] = Gemma4Config

    def __init__(
        self, model: Gemma4TT, text: Gemma4TextConfig, settings: Gemma4Config
    ) -> None:
        self.model = model
        self.text = text
        self.settings = settings
        self.last: _Decode | None = None
        self.timing = settings.timing

    # -- setup ---------------------------------------------------------------

    @classmethod
    def mesh_spec(cls, vllm_config: VllmConfig) -> MeshSpec:
        import ttnn

        del vllm_config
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
        if vllm_config.cache_config.block_size != BLOCK_SIZE:
            raise ValueError(f"Gemma 4 runs with --block-size {BLOCK_SIZE}")
        ckpt = Checkpoint(cfg.model)
        max_batch = vllm_config.scheduler_config.max_num_seqs
        logger.info(
            f"Gemma4 N300: loading {ckpt.root} for max_batch={max_batch} "
            f"max_seq_len={cfg.max_model_len}"
        )
        model = Gemma4TT(mesh, ckpt, max_batch=max_batch, max_seq_len=cfg.max_model_len)
        text = cfg.hf_config.get_text_config()
        assert isinstance(text, Gemma4TextConfig)
        return cls(model, text, model_settings(vllm_config, Gemma4Config))

    def kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        """One spec per layer, so vLLM forms 5 sliding groups and 1 global group.

        Heads are per chip. The dtype only sizes vLLM's page accounting (see
        kv_cache_memory); the device stores BFP8.
        """
        dims = attention_dims(self.text)
        widest = max(heads // self.model.tp * dim for dim, heads in dims.values())
        out: dict[str, KVCacheLayerConfig] = {}
        assert self.text.layer_types is not None
        for i, kind in enumerate(self.text.layer_types):
            dim, heads = dims[kind]
            n_kv = heads // self.model.tp
            spec = AttentionSpec(
                block_size=BLOCK_SIZE * widest // (n_kv * dim),
                num_kv_heads=n_kv,
                head_size=dim,
                dtype=torch.bfloat16,
            )
            name = f"model.layers.{i}.self_attn"
            if kind == SLIDING:
                out[name] = SlidingWindowManager.layer_config(
                    spec, sliding_window=self.text.sliding_window
                )
            else:
                out[name] = FullAttentionManager.layer_config(spec)
        return out

    def kv_cache_memory(self) -> int:
        """The KV pool of BFP8 blocks, in the bytes of the bfloat16 specs."""
        pool = self.settings.kv_pool_gib * 2**30
        return int(pool * 2 / BFP8_BYTES)  # bfloat16 is 2 bytes a value

    def init_kv_cache(self, config: KVCacheConfig) -> None:
        """Allocate vLLM's plan: layers whose pages start at the same byte share a
        buffer, and each group's layers read its page table."""
        configs = self.kv_cache_layer_configs()
        names = list(configs)
        group_of: dict[str, int] = {}
        for g, group in enumerate(config.kv_cache_groups):
            for name in group.kv_cache_specs:
                group_of[name] = g
        # Every layer's pages have the same bytes. In a layer-outermost plan
        # (block_stride = page) whose layers start on whole regions of
        # num_blocks pages, layers with the same start share every page.
        page = configs[names[0]].spec.page_size_bytes
        region = page * config.num_blocks
        start_of: dict[str, int] = {}
        for tensor in config.kv_cache_tensors:
            if tensor.block_stride != page:
                raise ValueError(f"unexpected KV cache plan: {tensor}")
            for i, name in enumerate(tensor.layers):
                start = tensor.offset + i * tensor.layer_stride
                if name in start_of or start % region:
                    raise ValueError(f"unexpected KV cache plan for {name}")
                start_of[name] = start
        if set(start_of) != set(names) or set(group_of) != set(names):
            raise ValueError("vLLM's KV cache plan does not cover every layer")
        buffers = {start: b for b, start in enumerate(sorted(set(start_of.values())))}
        shapes = []
        for name in names:
            spec = configs[name].spec
            assert isinstance(spec, AttentionSpec)
            shapes.append(
                (config.num_blocks, spec.num_kv_heads, spec.block_size, spec.head_size)
            )
        assert self.text.layer_types is not None
        cache = KvCache(
            self.model.mesh,
            self.text.layer_types,
            shapes,
            [buffers[start_of[n]] for n in names],
            [group_of[n] for n in names],
            self.model.precision.kv_cache,
        )
        self.model.use_kv(cache)
        logger.info(
            f"Gemma4 N300: KV pool of {cache.num_blocks} blocks, {len(buffers)} "
            f"shared K/V buffers, {cache.groups} groups with block sizes "
            f"{cache.block_sizes}"
        )

    def warmup(self) -> None:
        """Build the prefill programs of every padded length, then capture the
        decode traces of every batch size.

        Warmup writes go to blocks of a script table, or to the null block 0 for
        decode; the pool holds no request yet.
        """
        m = self.model
        longest = min(PASS_TOKENS, m.max_seq_len)
        lengths = sorted(
            {
                min(n, longest)
                for n in [TILE, *range(PIECE_ROWS, PASS_TOKENS + 1, PIECE_ROWS)]
            }
        )
        t0 = time.perf_counter()
        for n in lengths:
            m.prefill(torch.zeros(n, dtype=torch.long), 0, m.page_tables(1, n)[:, 0])
        t1 = time.perf_counter()
        groups = m.require_kv().groups
        # Run every decoder's programs before capturing any trace: capturing one
        # batch size before the others had compiled left the multi-row SAMPLE
        # traces drawing wrong tokens (2026-12-05 backend record).
        decoders = [m.decoder(b) for b in self.batch_sizes()]
        for decoder in decoders:
            positions = torch.full((decoder.batch,), -1)
            positions[0] = 0
            tables = torch.zeros(
                groups, decoder.batch, m.table_width, dtype=torch.int32
            )
            decoder.load(torch.zeros(decoder.batch), positions, tables)
            for kind in decoder.kinds:
                decoder.step(kind)
        for decoder in decoders:
            decoder.capture()
        logger.info(
            f"Gemma4 N300: prefill programs in {t1 - t0:.0f} s, decode traces in "
            f"{time.perf_counter() - t1:.0f} s"
        )

    def batch_sizes(self) -> list[int]:
        return [b for b in (1, 2, 4, 8, 16, 32) if b <= self.model.max_batch]

    def close(self) -> None:
        self.model.release_traces()

    # -- execution -----------------------------------------------------------

    def execute(self, batch: Batch) -> StepOutput:
        rows = np.arange(batch.num_rows)
        single = batch.ends - batch.starts == 1
        decode_rows = rows[single].tolist()
        prefill_rows = rows[~single].tolist()
        logit_rows: list[int] = []
        logits: list[torch.Tensor] = []
        t0 = time.perf_counter()
        # Prefill first: it reads its logits back, so the decode step submitted
        # after it overlaps with the host's next scheduler step.
        if prefill_rows:
            out = self._prefill(batch, prefill_rows)
            for i, row in zip(prefill_rows, out, strict=True):
                if batch.sample[i]:
                    logit_rows.append(i)
                    logits.append(row)
        t1 = time.perf_counter()
        device_tokens = None
        if decode_rows:
            host, device_tokens = self._decode(batch, decode_rows)
            for i, row in host:
                logit_rows.append(i)
                logits.append(row)
        if self.timing:
            logger.info(
                f"Gemma4 step: {len(prefill_rows)} prefill rows "
                f"{int((batch.ends - batch.starts)[~single].sum())} tokens "
                f"{(t1 - t0) * 1e3:.0f} ms, {len(decode_rows)} decode rows "
                f"{(time.perf_counter() - t1) * 1e3:.1f} ms to submit"
            )
        order = np.argsort(logit_rows, kind="stable")
        return StepOutput(
            logit_rows=[logit_rows[j] for j in order],
            logits=torch.stack([logits[j] for j in order]) if logits else None,
            device_tokens=device_tokens,
        )

    def _prefill(self, batch: Batch, rows: list[int]) -> list[torch.Tensor]:
        """Last-position logits of every prefill row.

        A piece starts on the KV block grid, so a chunk that starts off it
        recomputes the positions back to the grid. They are this request's own
        and get the same bits again (Gemma4TT.prefill_many).
        """
        if any(batch.pending[i] is not None for i in rows):
            raise ValueError("a prefill row starts with an unread device token")
        grid = self.model.require_kv().grid
        tables = batch.page_tables[:, rows]
        pieces = []
        for j, i in enumerate(rows):
            start = int(batch.starts[i]) // grid * grid
            pieces.append((batch.tokens[i].long(), start, tables[:, j]))
        return self.model.prefill_many(pieces)

    def _decode(
        self, batch: Batch, rows: list[int]
    ) -> tuple[list[tuple[int, torch.Tensor]], Any]:
        """Submit one decode step; host logits of rows sampled on the host, and a
        reader of the device tokens of the others."""
        import ttnn

        m = self.model
        decoder = m.decoder(len(rows))
        slots = batch.slots[rows].tolist()
        starts = batch.starts[rows].tolist()
        host = bool(batch.host_logits[rows].any()) or batch.device_sampling is None
        sampling = batch.device_sampling
        # Rows that sample nothing (a one-token prefill chunk) or that the host
        # samples get greedy parameters: theirs may not fit the device sampler.
        temperature = np.zeros(len(rows), dtype=np.float32)
        if sampling is not None:
            device_row = batch.sample[rows] & ~batch.host_logits[rows]
            temperature = np.where(device_row, sampling.temperature[rows], 0)
        sampled = bool((temperature > 0).any())
        kind = LOGITS if host else SAMPLE if sampled else GREEDY
        last = self.last
        replay = (
            last is not None
            and last.decoder is decoder
            and last.slots == slots
            and last.positions == starts
            and last.kind == kind != LOGITS
            and all(batch.pending[i] is not None for i in rows)
        )
        tables = batch.page_tables[:, rows]
        if replay:
            decoder.load_page_tables(tables)
        else:
            tokens = torch.tensor(
                [int(batch.tokens[i][batch.starts[i]]) for i in rows], dtype=torch.int32
            )
            for j, i in enumerate(rows):
                read = batch.pending[i]
                if read is not None:
                    tokens[j] = read()
            decoder.load(tokens, torch.tensor(starts), tables)
            if kind == SAMPLE and sampling is not None:
                decoder.load_sampling(
                    temperature.tolist(),
                    sampling.top_k[rows].tolist(),
                    sampling.top_p[rows].tolist(),
                    sampling.seed[rows].tolist(),
                )
        decoder.step(kind)
        self.last = _Decode(decoder, slots, [s + 1 for s in starts], kind)
        sample_rows = [i for i in rows if batch.sample[i]]
        if kind == LOGITS:
            values = decoder.read_logits()
            return [(i, values[j]) for j, i in enumerate(rows) if batch.sample[i]], None
        step_tokens = _Tokens(
            decoder.copy_out(tokens=True, blocking=False),
            ttnn.record_event(m.mesh, 0),
            decoder,
        )
        positions = {i: j for j, i in enumerate(rows)}
        num_rows = batch.num_rows  # the batch is not ours after this call

        def read() -> torch.Tensor:
            values = step_tokens.read()
            out = torch.full((num_rows,), -1, dtype=torch.int32)
            for i in sample_rows:
                out[i] = values[positions[i]]
            return out

        return [], read

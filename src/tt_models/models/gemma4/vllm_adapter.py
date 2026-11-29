"""vLLM TT plugin adapter for Gemma 4 26B-A4B on an N300.

Register it for a launch with

    TT_MODEL_CLASS_OVERRIDES=TTGemma4ForConditionalGeneration=tt_models.models.gemma4.vllm_adapter:Gemma4ForCausalLM

vLLM pages all 30 layers through its hybrid KV-cache manager: the sliding
layers as SlidingWindowSpec, the global ones as FullAttentionSpec (layout in
kv_cache.py). The model keeps no per-request state, so prefix caching, chunked
prefill, preemption and row moves need no adapter hooks.

Decode runs as a trace that also picks the tokens, greedily or with temperature,
top-k and top-p, and feeds them back, so with `sample_on_device_mode: decode_only`
consecutive steps need no host input and may overlap (the plugin's async decode,
contract 1). Any other sampling reads the logits to the host.

Prefill starts on the KV block grid (128 tokens with --block-size 64), where
vLLM's prefix hits and the plugin's chunk ends fall. vLLM's Python
streaming-input sessions can resume off that grid and are not supported.
"""

from __future__ import annotations

import faulthandler
import math
import os
import signal
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

import torch
from loguru import logger

from tt_models.models.gemma4.checkpoint import Checkpoint, attention_dims
from tt_models.models.gemma4.kv_cache import KvCache, kv_groups
from tt_models.models.gemma4.model import (
    DECODE_BATCHES,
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

if TYPE_CHECKING:
    from collections.abc import Sequence

    import ttnn
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheSpec
    from vllm_tt_plugin.model_input import TTSamplingParams

# `kill -USR1` on the engine process prints the stacks of all its threads, to see
# where a stalled server waits.
faulthandler.register(signal.SIGUSR1, all_threads=True)

# Device DRAM per chip for the shared KV pool; the rest of the 11.87 GiB holds the
# weights, prefill activations, decode traces and their inputs.
# GEMMA4_KV_POOL_GIB overrides it, for example to force preemption in a test.
KV_POOL_BYTES = int(float(os.environ.get("GEMMA4_KV_POOL_GIB", "2.0")) * 2**30)
BFP8_BYTES = 1088 / 1024  # per value: BFP8 tiles carry one exponent per 16 values


@dataclass
class DecodeOutput:
    """One submitted decode step, on device or on its way to the host."""

    decoder: Decoder
    rows: int  # rows the plugin asked for
    tokens: bool  # tokens, else logits
    host: Any = None


class Gemma4ForCausalLM:
    """Adapt Gemma4TT to the vLLM Tenstorrent plugin."""

    model_capabilities = {  # noqa: RUF012 - copied per instance
        "supports_prefix_caching": True,
        "supports_chunked_prefill": True,
        "supports_async_decode": True,
        "supports_sample_on_device": True,
        "max_device_top_k": MAX_TOP_K,
        "supports_device_penalties": False,
        "supports_device_grammar": False,
    }
    decode_input_update_contract = 1

    def __init__(self, model: Gemma4TT) -> None:
        """Wrap the model and configure instance capabilities."""
        self.model = model
        self.model_capabilities = dict(type(self).model_capabilities)
        self.tt_supported_decode_batch_sizes = [
            b for b in DECODE_BATCHES if b <= model.max_batch
        ]
        self._prefill_warmed = False
        # GEMMA4_TIMING=1 logs every prefill call's time.
        self.timing = os.environ.get("GEMMA4_TIMING") == "1"

    # -- setup ---------------------------------------------------------------

    @classmethod
    def initialize_vllm_model(
        cls,
        hf_config: Gemma4TextConfig,
        mesh_device: ttnn.MeshDevice,
        max_batch_size: int,
        max_seq_len: int,
        tt_data_parallel: int = 1,
        optimizations: object = None,  # noqa: ARG003 - plugin API
        **_: object,
    ) -> Self:
        """Load Gemma 4 using the vLLM plugin settings."""
        if tt_data_parallel != 1:
            raise ValueError(
                "Gemma 4 26B-A4B on N300 uses one 1x2 mesh; data parallelism is not "
                "supported"
            )
        name = getattr(hf_config, "name_or_path", None) or getattr(
            hf_config, "_name_or_path", None
        )
        ckpt = Checkpoint(name) if name else Checkpoint()
        logger.info(
            f"Gemma4 N300: loading {ckpt.root} for max_batch={max_batch_size} "
            f"max_seq_len={max_seq_len}"
        )
        model = Gemma4TT(
            mesh_device, ckpt, max_batch=max_batch_size, max_seq_len=max_seq_len
        )
        return cls(model)

    @classmethod
    def get_max_tokens_all_users(
        cls, model_name: str = "", num_devices: int = 2, **_: object
    ) -> int:
        """Return the number of token slots in the KV pool.

        Token slots of the KV pool: KV_POOL_BYTES over the bytes one token slot
        costs on a chip, a K and a V row in each buffer a KV-cache group spans.
        """
        cfg = Checkpoint(model_name).config if model_name else Checkpoint().config
        per_token = max(
            heads // min(num_devices, heads) * head_dim
            for head_dim, heads in attention_dims(cfg).values()
        )
        assert cfg.layer_types is not None
        layers_per_group = kv_groups(cfg.layer_types).count(0)
        return int(KV_POOL_BYTES / (layers_per_group * 2 * per_token * BFP8_BYTES))

    @classmethod
    def get_kv_cache_spec(cls, vllm_config: VllmConfig) -> dict[str, KVCacheSpec]:
        """Build one KV-cache spec per layer.

        One spec per layer, so vLLM forms sliding and global KV-cache groups. The
        dtype only sizes vLLM's page accounting; the device stores BFP8.
        """
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
        from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

        text = vllm_config.model_config.hf_config.get_text_config()
        assert isinstance(text, Gemma4TextConfig)
        assert text.layer_types is not None
        dims = attention_dims(text)
        block = vllm_config.cache_config.block_size
        cls._check_chunk_grid(vllm_config, dims)
        extra = vllm_config.additional_config
        tt = extra.get("tt") if isinstance(extra, dict) else None
        if isinstance(tt, dict) and tt.get("sample_on_device_mode") == "all":
            raise ValueError(
                "Gemma 4 samples on the device in decode only; launch with "
                '"sample_on_device_mode": "decode_only"'
            )
        specs: dict[str, KVCacheSpec] = {}
        for i, kind in enumerate(text.layer_types):
            head_dim, heads = dims[kind]
            common = {
                "block_size": block,
                "num_kv_heads": heads,
                "head_size": head_dim,
                "dtype": torch.bfloat16,
            }
            if kind == "sliding_attention":
                specs[f"model.layers.{i}.self_attn"] = SlidingWindowSpec(
                    **common, sliding_window=text.sliding_window
                )
            else:
                specs[f"model.layers.{i}.self_attn"] = FullAttentionSpec(**common)
        return specs

    @staticmethod
    def _check_chunk_grid(
        vllm_config: VllmConfig, dims: dict[str, tuple[int, int]]
    ) -> None:
        """Check that vLLM schedules prefill on the KV block grid.

        Prefill must start on the KV block grid, the lcm of the group block sizes
        (Gemma4TT.prefill_many). vLLM's prefix hits fall on it; partial chunks end on
        the plugin's prefill_chunk_alignment, which must therefore be a multiple of it.
        """
        from vllm_tt_plugin.config import get_tt_prefill_chunk_alignment

        block = vllm_config.cache_config.block_size
        per_token = [heads * head_dim for head_dim, heads in dims.values()]
        grid = math.lcm(*(block * max(per_token) // t for t in per_token))
        if vllm_config.scheduler_config.enable_chunked_prefill:
            align = get_tt_prefill_chunk_alignment(vllm_config)
            if align == 0 or align % grid:
                raise ValueError(
                    f"--block-size {block} puts the KV block grid at {grid} tokens; "
                    "set additional_config tt.prefill_chunk_alignment to a multiple "
                    f"of it (now {align})"
                )

    def allocate_kv_cache_per_layer(
        self,
        per_layer_specs: Sequence[tuple[tuple[int, int, int, int], torch.dtype, int]],
    ) -> KvCache:
        """per_layer_specs: (shape, dtype, buffer index) per layer from vLLM's plan."""
        m = self.model
        layer_types = m.cfg.layer_types
        assert layer_types is not None
        shapes = [tuple(shape) for shape, _, _ in per_layer_specs]
        buffers = [idx for _, _, idx in per_layer_specs]
        cache = KvCache(
            m.mesh,
            layer_types,
            shapes,
            buffers,
            kv_groups(layer_types),
            m.precision.kv_cache,
        )
        m.use_kv(cache)
        # one layer of each group, whose vLLM page table stands for the group's
        self._group_layer = [
            next(i for i, kv in enumerate(cache.layers) if kv.group == g)
            for g in range(cache.groups)
        ]
        logger.info(
            f"Gemma4 N300: KV pool of {cache.num_blocks} blocks, {len(set(buffers))} "
            f"shared K/V buffers, {cache.groups} groups with block sizes "
            f"{cache.block_sizes}"
        )
        return cache

    def _group_tables(
        self, per_layer: list[torch.Tensor] | None, rows: int, *, check: bool = False
    ) -> torch.Tensor:
        """VLLM's per-layer page tables as int32 [groups, rows, width]."""
        if per_layer is None:
            raise ValueError("Gemma 4 requires per-layer page tables")
        tables = torch.stack([per_layer[i][:rows] for i in self._group_layer]).to(
            torch.int32
        )
        if check:  # the model's grouping must match vLLM's (see kv_groups)
            for i, kv in enumerate(self.model.require_kv().layers):
                if not torch.equal(
                    per_layer[i][:rows].to(torch.int32),
                    tables[kv.group, :, : per_layer[i].shape[1]],
                ):
                    raise RuntimeError(
                        f"layer {i} page table differs from its KV-cache group "
                        f"{kv.group}; kv_groups no longer matches vLLM"
                    )
        return tables

    # -- execution -----------------------------------------------------------

    def prefill_forward(
        self,
        tokens: torch.Tensor,
        start_pos: torch.Tensor,
        prompt_lens: Sequence[int] | torch.Tensor,
        page_table: torch.Tensor,  # noqa: ARG002 - plugin API
        kv_cache: KvCache,  # noqa: ARG002 - plugin API
        page_tables_per_layer: list[torch.Tensor] | None = None,
        sampling_params: TTSamplingParams | None = None,
        **_: object,
    ) -> torch.Tensor:
        """Run prefill for each requested range of positions.

        Row i computes tokens[i, start_pos[i]:prompt_lens[i]]; the cache holds the
        positions before. Returns the last position's logits of every row for
        vLLM's host sampler.
        """
        if sampling_params is not None:
            raise ValueError(
                "Gemma 4 samples on the device in decode only; launch with "
                '"sample_on_device_mode": "decode_only"'
            )
        rows = tokens.shape[0]
        tables = self._group_tables(page_tables_per_layer, rows, check=True)
        t0 = time.perf_counter()
        pieces = [
            (tokens[i, : int(prompt_lens[i])], int(start_pos[i]), tables[:, i])
            for i in range(rows)
        ]
        logits = self.model.prefill_many(pieces)
        if self.timing:
            n = sum(int(prompt_lens[i]) - int(start_pos[i]) for i in range(rows))
            logger.info(
                f"Gemma4 prefill: {rows} requests, {n} tokens, "
                f"{(time.perf_counter() - t0) * 1e3:.0f} ms"
            )
        return torch.stack(logits)[:, None, :]

    def decode_forward(
        self,
        tokens: torch.Tensor,
        start_pos: torch.Tensor,
        page_table: torch.Tensor,  # noqa: ARG002 - plugin API
        kv_cache: KvCache,  # noqa: ARG002 - plugin API
        enable_trace: bool = False,  # noqa: ARG002 - plugin API
        read_from_device: bool = True,
        page_tables_per_layer: list[torch.Tensor] | None = None,
        sampling_params: TTSamplingParams | None = None,
        slot_remap: torch.Tensor | None = None,
        reload_inputs: bool = True,
        reload_page_table: bool = False,
        reload_sampling_params: bool = False,
        **_: object,
    ) -> torch.Tensor | DecodeOutput:
        """Submit one decode step; tokens [B, 1] or logits [B, 1, V] when read.

        With reload_inputs False the step continues from the tokens and positions
        the previous step left on the device (contract 1). The model keeps no
        per-row state, so a slot remap only needs the full reload that comes with it.
        """
        rows = tokens.shape[0]
        decoder = self.model.decoder(rows)
        if slot_remap is not None and not reload_inputs:
            raise ValueError("a slot remap needs a full input reload")
        if reload_inputs:
            tables = self._group_tables(page_tables_per_layer, rows)
            decoder.load(tokens[:, 0], start_pos, tables)
        elif reload_page_table:
            decoder.load_page_tables(self._group_tables(page_tables_per_layer, rows))
        kind = LOGITS
        if sampling_params is not None:
            if reload_inputs or reload_sampling_params:
                self._load_sampling(decoder, sampling_params, start_pos)
            kind = SAMPLE if decoder.sampled else GREEDY
        decoder.step(kind)
        out = DecodeOutput(decoder, rows, tokens=sampling_params is not None)
        if not read_from_device:
            return out
        return self.process_decode_output_host(out)

    @staticmethod
    def _load_sampling(
        decoder: Decoder, params: TTSamplingParams, start_pos: torch.Tensor
    ) -> None:
        live = (torch.as_tensor(start_pos) >= 0).tolist()
        temperature = [
            float(t) if on else 0.0 for t, on in zip(params.temperature, live)
        ]
        decoder.sampled = any(t > 0 for t in temperature)
        if decoder.sampled:
            seed = params.seed
            seeds = (
                seed if isinstance(seed, (list, torch.Tensor)) else [seed] * len(live)
            )
            decoder.load_sampling(
                temperature,
                [int(k) for k in params.top_k],
                [float(p) for p in params.top_p],
                [None if s is None else int(s) for s in seeds],
            )

    def read_decode_output(
        self, tt_out: DecodeOutput, async_read: bool = False, **_: object
    ) -> tuple[DecodeOutput, list[Any]]:
        """Start the host copy of a step's output; (output, events to wait for)."""
        import ttnn

        tt_out.host = tt_out.decoder.copy_out(tt_out.tokens, blocking=not async_read)
        events = [ttnn.record_event(self.model.mesh, 0)] if async_read else []
        return tt_out, events

    def process_decode_output_host(
        self, tt_out: DecodeOutput, is_tokens: bool = False, **_: object
    ) -> torch.Tensor:
        """[B, 1] token ids or [B, 1, V] logits. Any events must have completed."""
        del is_tokens  # the output knows what it holds
        if tt_out.host is None:
            self.read_decode_output(tt_out)
        if tt_out.tokens:
            tokens = tt_out.decoder.tokens_from(tt_out.host)
            return tokens[: tt_out.rows, None]
        return self.model.host_logits(tt_out.host)[: tt_out.rows, None, :]

    # -- lifecycle -------------------------------------------------------------

    def warmup_model_prefill(
        self,
        kv_cache: KvCache,  # noqa: ARG002 - plugin API
        enable_trace: bool,  # noqa: ARG002 - plugin API
        can_sample_on_device: bool,  # noqa: ARG002 - plugin API
        **_: object,
    ) -> None:
        """Build the prefill programs of every padded length before any trace.

        One piece of every padded length from position 0; a pass of several pieces
        and a continuation run the same programs on the same row counts. The pool
        holds no request yet, and the warmup writes into blocks of a script table.
        """
        if self._prefill_warmed:
            return
        self._prefill_warmed = True
        m = self.model
        # One real length per padded shape; a length past max_seq_len is refused,
        # and its shape is warmed by the longest length that pads to it.
        longest = min(PASS_TOKENS, m.max_seq_len)
        lengths = sorted(
            {
                min(n, longest)
                for n in [TILE, *range(PIECE_ROWS, PASS_TOKENS + 1, PIECE_ROWS)]
            }
        )
        t0 = time.perf_counter()
        for n in lengths:
            try:
                tables = m.page_tables(1, n)[:, 0]
            except ValueError:
                logger.warning(
                    f"Gemma4 N300: the KV pool cannot warm {n}-token prefills"
                )
                break
            m.prefill(torch.zeros(n, dtype=torch.long), 0, tables)
        logger.info(
            f"Gemma4 N300: prefill programs built in {time.perf_counter() - t0:.0f} s"
        )

    def warmup_model_decode(
        self,
        kv_cache: KvCache,  # noqa: ARG002 - plugin API
        max_batch_size: int,  # noqa: ARG002 - plugin API
        num_blocks: int,  # noqa: ARG002 - plugin API
        can_sample_on_device: bool,  # noqa: ARG002 - plugin API
        enable_trace: bool,
        **_: object,
    ) -> None:
        """Compile every decode batch size, then (second call) capture its traces.

        The zero page tables send every write to the null block 0.
        """
        m = self.model
        groups = m.require_kv().groups
        for batch in self.tt_supported_decode_batch_sizes:
            decoder = m.decoder(batch)
            positions = torch.full((batch,), -1)
            positions[0] = 0
            tables = torch.zeros(groups, batch, m.table_width, dtype=torch.int32)
            decoder.load(torch.zeros(batch), positions, tables)
            if enable_trace:
                decoder.capture()
            else:
                for kind in decoder.kinds:
                    decoder.step(kind)

    def release_persistent_capture(self) -> None:
        """Release the persistent decode traces."""
        self.model.release_traces()

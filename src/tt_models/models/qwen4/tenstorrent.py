"""Hybrid Qwen4 text model with resident Wormhole experts and host recurrent state."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import ClassVar

import torch
from huggingface_hub import snapshot_download
from pydantic import BaseModel, ConfigDict, Field
from transformers.cache_utils import DynamicCache
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm_tenstorrent.model import MeshSpec, StepOutput, model_settings

from tt_models.models.gemma4.common import WeightLoader
from tt_models.models.qwen4.dense import configure_dense
from tt_models.models.qwen4.device_block import DeviceBlock
from tt_models.models.qwen4.device_qsa import DeviceQSA, QSAStep, ResidentQSABlock
from tt_models.models.qwen4.experts import DeviceExperts
from tt_models.models.qwen4.gdn_cache import DeviceGDNCache, ResidentGDNBlock
from tt_models.models.qwen4.head import Head
from tt_models.models.qwen4.mtp import Predictor
from tt_models.models.qwen4.qsa import ATTENTION, install_qsa_fast_path, new_cache
from tt_models.models.qwen4.reference import Reference


@dataclass
class _Sequence:
    tokens: torch.Tensor
    cache: DynamicCache
    draft_cache: DynamicCache | None
    pending_hidden: torch.Tensor | None = None


class Qwen4Config(BaseModel):
    """Qwen4 keys under additional_config.tenstorrent."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    int4_ple: bool = True
    resident_gdn_blocks: bool = False
    resident_qsa_blocks: bool = False
    bfp8_qsa_cache: bool = True
    dense_int8_mib: int = Field(default=512, ge=0)
    prefill_chunk: int = Field(default=64, ge=32, le=256, multiple_of=32)


class Qwen4:
    max_device_top_k = 1
    config_type: ClassVar[type[BaseModel]] = Qwen4Config

    @classmethod
    def mesh_spec(cls, vllm_config):
        del vllm_config
        return MeshSpec(shape=(1, 2), fabric="FABRIC_1D")

    @classmethod
    def load(cls, vllm_config, mesh):
        cfg = vllm_config.model_config
        path = Path(cfg.model)
        if not path.is_dir():
            path = Path(
                snapshot_download(
                    cfg.model, revision=cfg.revision, local_files_only=True
                )
            )
        model = cls(
            path,
            mesh,
            speculative=vllm_config.speculative_config is not None,
            settings=model_settings(vllm_config, Qwen4Config),
        )
        model.prefix_caching = vllm_config.cache_config.enable_prefix_caching
        model.block_size = vllm_config.cache_config.block_size
        model.pool_bytes = (
            vllm_config.cache_config.kv_cache_memory_bytes or model.pool_bytes
        )
        return model

    def __init__(
        self,
        snapshot: Path,
        mesh,
        *,
        speculative: bool,
        settings: Qwen4Config | None = None,
    ):
        self.settings = settings if settings is not None else Qwen4Config()
        self.block_size = 16
        self.pool_bytes = 2 * 2**30
        cache = Path("cache/qwen4")
        self.target = Reference(
            snapshot,
            ple_cache_dir=cache if self.settings.int4_ple else None,
            attn_implementation=ATTENTION,
        )
        self.mixer = self.target.model.hyper_connection_mixer
        self.target.model.set_submodule("hyper_connection_mixer", torch.nn.Identity())
        self.predictor = (
            Predictor(self.target.config, self.target.weights) if speculative else None
        )
        install_qsa_fast_path(self.target.model)
        if self.predictor is not None:
            install_qsa_fast_path(self.predictor)
        self.slots: dict[int, _Sequence] = {}
        self.prefix_caching = False
        self.prefixes: deque[_Sequence] = deque(maxlen=2)

        revision = snapshot.resolve().name
        if not (len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)):
            revision = sha256(str(snapshot.resolve()).encode()).hexdigest()
        path = cache / revision / "expert-silu-bfp4-v1"
        path.mkdir(parents=True, exist_ok=True)
        loader = WeightLoader(mesh, path)
        program = DeviceExperts.program(mesh, self.target.config)
        self.head = Head(program.place, loader, self.target.head)
        if self.predictor is not None:
            self.predictor.set_submodule(
                "layers.0.mlp.experts",
                DeviceExperts(
                    program, loader, self.target.weights, "mtp.layers.0.mlp.experts"
                ),
            )
        for i, layer in enumerate(self.target.model.layers):
            layer.set_submodule(
                "mlp.experts",
                DeviceExperts(
                    program,
                    loader,
                    self.target.weights,
                    f"model.language_model.layers.{i}.mlp.experts",
                ),
            )

        kinds = self.target.config.layer_types
        assert kinds is not None
        self.device_gdn_layers = [
            i
            for i, kind in enumerate(kinds)
            if self.settings.resident_gdn_blocks
            and kind == "linear_attention"
            and i + 1 not in (self.target.config.ple_layer_ids or [])
        ]
        self.device_qsa_layers = [
            i
            for i, kind in enumerate(kinds)
            if self.settings.resident_qsa_blocks and kind == "indexed_attention"
        ]
        ratio = self.target.config.indexer_compress_ratio
        budget = self.target.config.indexer_budget
        self.dense_qsa_limit = (
            ((budget // ratio + 1) * ratio - 1) if budget and ratio else 0
        )
        resident = set(self.device_gdn_layers) | set(self.device_qsa_layers)
        for i in self.device_gdn_layers:
            layer = self.target.model.layers[i]
            block = DeviceBlock(
                loader, self.target.weights, i, self.target.config, layer
            )
            self.target.model.layers[i] = ResidentGDNBlock(
                layer,
                block,
                i,
                run_end=i + 1 not in resident,
                next_qsa=i + 1 in self.device_qsa_layers,
            )
        for i in self.device_qsa_layers:
            layer = self.target.model.layers[i]
            block = DeviceQSA(
                loader,
                self.target.weights,
                i,
                self.target.config,
                layer,
                limit=self.dense_qsa_limit,
                bfp8=self.settings.bfp8_qsa_cache,
            )
            self.target.model.layers[i] = ResidentQSABlock(
                layer, block, i, run_end=i + 1 not in resident
            )

        if self.settings.dense_int8_mib:
            configure_dense(
                self.target.model, cache_bytes=self.settings.dense_int8_mib * 2**20
            )

    def kv_cache_layer_configs(self):
        # Each indexed layer stores BF16 K/V and one raw indexer key per token.
        cfg = self.target.config
        assert cfg.indexer_head_dim is not None
        assert cfg.layer_types is not None
        width = cfg.num_key_value_heads * cfg.head_dim + cfg.indexer_head_dim * 5 // 8
        spec = AttentionSpec(
            block_size=self.block_size,
            num_kv_heads=1,
            head_size=width,
            dtype=torch.bfloat16,
        )
        names = [
            f"model.layers.{i}.self_attn"
            for i, kind in enumerate(cfg.layer_types)
            if kind == "indexed_attention"
        ]
        if self.predictor is not None:
            names.append("mtp.layers.0.self_attn")
        return {name: FullAttentionManager.layer_config(spec) for name in names}

    def kv_cache_memory(self):
        return self.pool_bytes

    def init_kv_cache(self, config):
        del config
        self.slots.clear()

    def _new_cache(self):
        cache = new_cache(self.target.config, self.device_qsa_layers)
        for idx in self.device_gdn_layers:
            cache.layers[idx] = DeviceGDNCache()
        return cache

    @torch.inference_mode()
    def warmup(self):
        cache = self._new_cache()
        draft_cache = self.predictor.new_cache() if self.predictor is not None else None
        for length in (self.settings.prefill_chunk, 1, 2):
            ids = torch.zeros(1, length, dtype=torch.long)
            qsa_step = (
                QSAStep(cache.get_seq_length(), length)
                if self.device_qsa_layers and length <= 2
                else None
            )
            streams = self.target.model(
                input_ids=ids,
                cache=cache,
                use_cache=True,
                device_decode=bool(self.device_gdn_layers and length <= 2),
                qsa_step=qsa_step,
            ).last_hidden_state
            hidden = self.mixer(streams[:, -min(length, 2) :])
            if self.predictor is None:
                self.head.logits(hidden)
            else:
                self.head.greedy(hidden)
                assert draft_cache is not None
                draft = self.predictor(
                    self.target.model.embed_tokens(ids), streams, draft_cache
                )
                self.head.greedy(draft[:, -1])

    def release_slot(self, slot: int):
        self.slots.pop(slot, None)

    def close(self):
        self.slots.clear()
        self.prefixes.clear()

    def _reuse_prefix(self, seq, tokens):
        if self.prefix_caching:
            for snapshot in sorted(
                self.prefixes, key=lambda s: s.tokens.numel(), reverse=True
            ):
                length = snapshot.tokens.numel()
                if seq.tokens.numel() < length < len(tokens) and torch.equal(
                    tokens[:length], snapshot.tokens
                ):
                    return deepcopy(snapshot)
        return seq

    def _save_prefix(self, seq):
        length = seq.tokens.numel()
        if (
            self.prefix_caching
            and length in (1024, 2048, 4096, 8192)
            and not any(
                torch.equal(snapshot.tokens, seq.tokens) for snapshot in self.prefixes
            )
        ):
            self.prefixes.append(deepcopy(seq))

    def _sequence(self, tokens, slot, start):
        seq = self.slots.get(slot)
        if seq is None or start == 0 or not torch.equal(seq.tokens, tokens[:start]):
            seq = _Sequence(
                tokens[:0],
                self._new_cache(),
                self.predictor.new_cache() if self.predictor else None,
            )
            self.slots[slot] = seq
        return seq

    def _row(self, batch, row, drafts, *, greedy, speculative):
        tokens = batch.tokens[row][: int(batch.ends[row])].long()
        start = int(batch.starts[row])
        if batch.pending[row] is not None:
            tokens[start] = batch.pending[row]()
        slot = int(batch.slots[row])
        seq = self._sequence(tokens, slot, start)
        seq = self.slots[slot] = self._reuse_prefix(
            seq, tokens[: len(tokens) - len(drafts)]
        )
        offset = len(seq.tokens)
        accepted = []
        # Preserve both per-token recurrent states when the target verifies a draft
        # in one pass. The convolution, PLE, indexer, KV and GDN caches crop together.
        end = len(tokens) - len(drafts)
        first = max(offset, end - 1) if drafts else len(tokens)
        groups = (
            list(tokens[offset:first].split(self.settings.prefill_chunk))
            if first > offset
            else []
        )
        if drafts:
            groups.append(tokens[first:])
        logits = None
        proposal = []
        for idx, group in enumerate(groups):
            verify = bool(drafts) and idx == len(groups) - 1
            if verify:
                seq.cache.activate_past_recording(recurrent_states_to_keep=2)
            sample = bool(batch.sample[row]) and idx == len(groups) - 1
            decode = bool(sample and offset and len(group) <= 2)
            qsa_step = (
                QSAStep(offset, len(group))
                if self.device_qsa_layers
                and decode
                and offset + len(group) <= self.dense_qsa_limit
                else None
            )
            streams = self.target.model(
                input_ids=group[None],
                cache=seq.cache,
                use_cache=True,
                device_decode=bool(self.device_gdn_layers and decode),
                qsa_step=qsa_step,
            ).last_hidden_state
            logits = None
            if sample:
                n = 2 if verify else 1
                hidden = self.mixer(streams[:, -n:])
                scores = (
                    self.head.greedy(hidden) if greedy else self.head.logits(hidden)
                )
                logits = scores[-1]
                if verify:
                    if int(scores[0]) == drafts[0]:
                        accepted.append(drafts[0])
                    else:
                        group = group[:-1]
                        streams = streams[:, :-1]
                        logits = scores[0]
            if verify or seq.cache.is_recording_past(0):
                seq.cache.crop(-int(verify and not accepted))
            if speculative:
                proposal = self._draft(seq, group, streams, logits)
            offset += len(group)
            seq.tokens = tokens[:offset].clone()
            if not sample:
                self._save_prefix(seq)
        return logits, accepted, proposal

    def _draft(self, seq, group, streams, logits):
        proposal = []
        assert self.predictor is not None
        # Finish an unsampled chunk's final pair when its next token arrives.
        hidden = streams
        shifted = group[1:]
        if seq.pending_hidden is not None:
            hidden = torch.cat([seq.pending_hidden, streams], dim=1)
            shifted = group
        if logits is not None:
            shifted = torch.cat([shifted, logits.reshape(1)])
            seq.pending_hidden = None
        else:
            seq.pending_hidden = streams[:, -1:].clone()
            hidden = hidden[:, :-1]
        if shifted.numel():
            draft_hidden = self.predictor(
                self.target.model.embed_tokens(shifted[None]),
                hidden,
                seq.draft_cache,
            )
            if logits is not None:
                proposal = [int(self.head.greedy(draft_hidden[:, -1])[0])]
        return proposal

    @torch.inference_mode()
    def execute(self, batch):
        rows, logits = [], []
        tokens = torch.full((batch.num_rows,), -1, dtype=torch.int32)
        for row in range(batch.num_rows):
            greedy = batch.device_sampling is not None and not batch.host_logits[row]
            result, _, _ = self._row(batch, row, [], greedy=greedy, speculative=False)
            if result is not None and greedy:
                tokens[row] = result
            elif result is not None:
                rows.append(row)
                logits.append(result)
        return StepOutput(
            rows,
            torch.stack(logits) if logits else None,
            (lambda: tokens) if len(rows) < int(batch.sample.sum()) else None,
        )

    @torch.inference_mode()
    def execute_speculative(self, batch, draft_tokens):
        from vllm_tenstorrent.model import SpecStepOutput

        sampled, proposals = [], []
        for row, drafts in enumerate(draft_tokens):
            logits, accepted, proposal = self._row(
                batch, row, drafts, greedy=True, speculative=True
            )
            sampled.append([] if logits is None else [*accepted, int(logits)])
            proposals.append(proposal)
        return SpecStepOutput(sampled, proposals)

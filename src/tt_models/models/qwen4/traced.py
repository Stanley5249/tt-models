"""Single-sequence vLLM MTP execution on the traced N300d decoder."""

from pathlib import Path

import torch
import ttnn
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm_tenstorrent.model import MeshSpec, NoConfig, SpecStepOutput

from tt_models.common.mesh import KERNEL_CONFIG
from tt_models.models.qwen4.attention import DENSE_TOKENS
from tt_models.models.qwen4.model import Qwen4TT


class TracedQwen4(Qwen4TT):
    config_type = NoConfig
    max_device_top_k = 1
    max_drafts = 3

    @classmethod
    def mesh_spec(cls, vllm_config):
        spec = vllm_config.speculative_config
        if spec is None:
            raise ValueError("Traced Qwen4 requires MTP")
        if vllm_config.scheduler_config.max_num_seqs != 1:
            raise ValueError("Traced Qwen4 requires --max-num-seqs 1")
        if vllm_config.model_config.max_model_len > DENSE_TOKENS:
            raise ValueError(f"Traced Qwen4 supports contexts up to {DENSE_TOKENS}")
        return MeshSpec(
            shape=(1, 2),
            fabric="FABRIC_1D",
            trace_region_size=400_000_000,
            worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size()
            - KERNEL_CONFIG,
        )

    @classmethod
    def load(cls, vllm_config, mesh):
        cfg = vllm_config.model_config
        snapshot = Path(cfg.model)
        model = cls(
            mesh,
            snapshot,
            Path("cache/qwen4-decode") / snapshot.resolve().name,
            max_seq_len=cfg.max_model_len,
        )
        model.depth = vllm_config.speculative_config.num_speculative_tokens
        model.scheduler_block = vllm_config.cache_config.block_size
        return model

    def kv_cache_layer_configs(self):
        # One scheduler block reserves its positions in the single resident sequence.
        self.spec = AttentionSpec(
            block_size=self.scheduler_block,
            num_kv_heads=1,
            head_size=self.cfg.head_dim,
            dtype=torch.bfloat16,
        )
        return {"decoder": FullAttentionManager.layer_config(self.spec)}

    def kv_cache_memory(self):
        return (
            1 + -(-self.max_seq_len // self.scheduler_block)
        ) * self.spec.page_size_bytes

    def init_kv_cache(self, config):
        pass

    def warmup(self):
        self.prepare(chain=self.depth > 1)

    def close(self):
        for trace, _ in self.traces.values():
            ttnn.release_trace(self.mesh, trace)
        self.traces.clear()

    def release_slot(self, slot):
        self.reset()

    def execute_speculative(self, batch, draft_tokens):
        end = int(batch.ends[0])
        tokens = batch.tokens[0][:end].tolist()
        # Replay any prefix skipped by vLLM. Keep the last unsampled prompt row
        # for the next chunk so MTP always sees its true next embedding.
        sample = bool(batch.sample[0])
        limit = end if sample else end - 1
        if draft_tokens[0]:
            got, drafts = self.advance(
                tokens[self.position : end], verify=True, depth=self.depth
            )
        else:
            while self.position < limit:
                first = self.position
                rows = max(r for r in self.steps if first + r <= limit)
                stop = first + rows
                got, drafts = self.advance(
                    tokens[first:stop],
                    next_token=tokens[stop] if stop < end else None,
                    depth=1 if stop < end else self.depth,
                )
            if sample:
                got = got[-1:]
        return SpecStepOutput([got if sample else []], [drafts if sample else []])

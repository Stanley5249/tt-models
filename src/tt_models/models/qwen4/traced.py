"""Single-sequence vLLM serving with the device decoder and host sampling."""

from pathlib import Path

import torch
import ttnn
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm_tenstorrent.model import MeshSpec, NoConfig, StepOutput

from tt_models.common.mesh import KERNEL_CONFIG
from tt_models.models.qwen4.attention import DENSE_TOKENS
from tt_models.models.qwen4.checkpoint import cache_revision, snapshot_path
from tt_models.models.qwen4.model import Qwen4TT


class TracedQwen4(Qwen4TT):
    """Replay one target step and return its logits to vLLM's sampler."""

    spec: AttentionSpec
    config_type = NoConfig
    max_device_top_k = 0

    @classmethod
    def mesh_spec(cls, vllm_config):
        if vllm_config.speculative_config:
            raise ValueError("Traced Qwen4 requires target-only decoding")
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
        snapshot = snapshot_path(cfg)
        cache = Path("cache/qwen4-decode") / cache_revision(snapshot)
        cache.mkdir(parents=True, exist_ok=True)
        model = cls(mesh, snapshot, cache, max_seq_len=cfg.max_model_len, mtp=False)
        block = vllm_config.cache_config.block_size
        model.spec = AttentionSpec(
            block_size=block,
            num_kv_heads=1,
            head_size=model.cfg.head_dim,
            dtype=torch.bfloat16,
        )
        return model

    def kv_cache_layer_configs(self):
        # The decoder reserves physical pages for one complete sequence at load.
        return {"decoder": FullAttentionManager.layer_config(self.spec)}

    def kv_cache_memory(self):
        blocks = -(-self.max_seq_len // self.spec.block_size)
        return (blocks + 1) * self.spec.page_size_bytes

    def init_kv_cache(self, config):
        pass

    def warmup(self):
        self.prepare(write_logits=True)

    def close(self):
        for trace, _ in self.traces.values():
            ttnn.release_trace(self.mesh, trace)
        self.traces.clear()

    def release_slot(self, slot):
        del slot
        self.reset()

    def execute(self, batch):
        end = int(batch.ends[0])
        # The private device cache starts empty even if the scheduler reused a prefix.
        tokens = batch.tokens[0][:end]
        if self.position >= end:
            raise ValueError("scheduler step contains no new tokens")
        while True:
            _, buffer = self.prefill_chunk(tokens)
            if self.position == end:
                break
        if not batch.sample[0]:
            return StepOutput([], None)
        scores = self.host_logits(buffer, self.last_rows)
        return StepOutput([0], scores[-1:])

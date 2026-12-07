"""Teacher-forced BF16 reference on a host smaller than the text checkpoint."""

import json
from pathlib import Path
from typing import cast

import torch
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextModel,
    Qwen4ExpTextRotaryEmbedding,
)

from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.ple import HostPLE


class _Rows(torch.nn.Module):
    """Use the upstream hash and recurrence, fetching the rows from the original shards."""

    def __init__(self, table: HostPLE):
        super().__init__()
        self.table = table
        self.register_buffer("weight", torch.empty(0), persistent=False)

    def forward(self, ids):
        return self.table.gather(ids)


class Reference:
    """Load the Transformers text backbone using immutable tensor views."""

    def __init__(
        self,
        snapshot: Path,
        *,
        ple_cache_dir: Path | None = None,
        attn_implementation: str = "eager",
    ):
        raw = json.loads((snapshot / "config.json").read_bytes())["text_config"]
        self.config = Qwen4ExpTextConfig.from_dict(
            raw, attn_implementation=attn_implementation
        )
        self.weights = Weights(snapshot)
        with torch.device("meta"):
            self.model = Qwen4ExpTextModel(self.config)
        self.model.rotary_emb = Qwen4ExpTextRotaryEmbedding(self.config)
        for number in self.config.ple_layer_ids or []:
            layer = cast("Qwen4ExpTextDecoderLayer", self.model.layers[number - 1])
            assert layer.ple is not None
            embedding = layer.ple.ple_embedding
            embedding.set_submodule(
                "ngram_embedding", _Rows(HostPLE(snapshot, cache_dir=ple_cache_dir))
            )
        state = {
            k: self.weights.tensor("model.language_model." + k)
            for k in self.model.state_dict()
        }
        self.model.load_state_dict(state, assign=True, strict=True)
        self.model.requires_grad_(False).eval()
        self.head = self.weights.tensor("lm_head.weight")

    @torch.inference_mode()
    def logits(self, input_ids: torch.Tensor):
        hidden = self.model(input_ids=input_ids, use_cache=False).last_hidden_state
        return torch.nn.functional.linear(hidden, self.head).float()

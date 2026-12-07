"""Qwen4's single-layer MTP drafter, sharing the target embedding and LM head."""

import copy

import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRMSNorm,
    Qwen4ExpTextRotaryEmbedding,
)

from tt_models.models.qwen4.qsa import new_cache


class Predictor(torch.nn.Module):
    def __init__(self, cfg, weights):
        super().__init__()
        self.config = copy.deepcopy(cfg)
        self.config.num_hidden_layers = 1
        self.config.layer_types = ["indexed_attention"]
        self.config.ple_layer_ids = []
        h = cfg.hidden_size
        with torch.device("meta"):
            self.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm(h, eps=cfg.rms_norm_eps)
            self.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm(
                h * cfg.hc_count, eps=cfg.rms_norm_eps
            )
            self.fc_embedding = torch.nn.Linear(h, h, bias=False)
            self.fc_hidden = torch.nn.Linear(h, h, bias=False)
            self.layers = torch.nn.ModuleList(
                [Qwen4ExpTextDecoderLayer(self.config, 0)]
            )
            self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(
                cfg, use_combine=False
            )
        self.load_state_dict(
            {k: weights.tensor("mtp." + k) for k in self.state_dict()}, assign=True
        )
        self.rotary = Qwen4ExpTextRotaryEmbedding(self.config)
        self.requires_grad_(False).eval()

    def new_cache(self):
        return new_cache(self.config)

    def forward(self, embeds, streams, cache):
        """Pair the next known token embedding with the preceding target residual streams."""
        count = self.config.hc_count
        branch = self.fc_hidden(
            self.pre_fc_norm_hidden(streams).unflatten(-1, (count, -1))
        )
        hidden = (
            branch + self.fc_embedding(self.pre_fc_norm_embedding(embeds)).unsqueeze(-2)
        ).flatten(-2)
        start = cache.get_seq_length()
        positions = torch.arange(start + hidden.size(1))
        rotary = self.rotary(hidden, positions[None, None].expand(3, 1, -1))
        mask = positions[None, :] <= positions[start:, None]
        causal = torch.zeros_like(mask, dtype=hidden.dtype).masked_fill_(
            ~mask, torch.finfo(hidden.dtype).min
        )
        streams = self.layers[0](
            hidden, rotary, attention_mask=causal[None, None], cache=cache
        )
        return self.hyper_connection_mixer(streams)

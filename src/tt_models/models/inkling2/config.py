"""The shape of Inkling 2 Mini, read from the checkpoint's config.json."""

from dataclasses import dataclass, fields
from typing import Any, Self


@dataclass(frozen=True)
class Visit:
    """One run of a decoder layer. Core layers run once per loop pass."""

    number: int  # position in the order of execution
    layer: int
    loop: int  # 0 for the first pass, the prelude and the coda


@dataclass(frozen=True)
class Config:
    """Text model settings, under the names of config.json."""

    hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    unpadded_vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    d_rel: int
    rel_extent: int
    log_scaling_n_floor: int
    log_scaling_alpha: float
    rms_norm_eps: float
    qk_l2_clip_threshold: float
    rel_l2_clip_threshold: float
    local_layer_ids: tuple[int, ...]
    sconv_kernel_size: int
    sliding_window_size: int
    final_logit_softcapping: float
    n_layers_per_attn_res_block: int
    n_routed_experts: int
    num_experts_per_tok: int
    intermediate_size: int
    mlp_gate_softcap: float
    mlp_up_softcap: float
    route_scale: float
    core_start: int
    core_end: int
    num_passes: int
    gate_rank: int

    @classmethod
    def parse(cls, config: dict[str, Any]) -> Self:
        """Read the `text_config` of config.json."""
        text = config["text_config"]
        # What this implementation assumes.
        assert text["use_value_norm_no_gamma"]
        assert text["attn_res_normalize_values"]
        assert text["n_shared_experts"] == 0
        flat = (
            text
            | text["loop_config"]
            | {"local_layer_ids": tuple(text["local_layer_ids"])}
        )
        return cls(**{f.name: flat[f.name] for f in fields(cls)})

    def is_local(self, layer: int) -> bool:
        """Whether a layer attends to a sliding window only."""
        return layer in self.local_layer_ids

    @property
    def core(self) -> range:
        """The layers that run once per pass."""
        return range(self.core_start, self.core_end)

    @property
    def visits(self) -> list[Visit]:
        """Every run of a layer, in order: prelude, passes of the core, coda."""
        order = [(i, 0) for i in range(self.core_start)]
        order += [(i, p) for p in range(self.num_passes) for i in self.core]
        order += [(i, 0) for i in range(self.core_end, self.num_hidden_layers)]
        return [Visit(n, *visit) for n, visit in enumerate(order)]

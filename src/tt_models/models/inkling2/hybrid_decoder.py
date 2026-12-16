"""Text-only Inkling decoder with TT token attention, experts, and logits.

This is a bring-up path, not a vLLM model. Transformers runs the attention
projections, loop controllers, caches, and final logit softcap on CPU.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch
import ttnn
from torch import nn
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopShortConvolution,
)

from tt_models.common.device import HIFI3
from tt_models.common.ops.feed_forward import FeedForwardOp, down_blocks, gate_up_units
from tt_models.common.ops.placement import Placement
from tt_models.common.ops.routed_experts import routed_experts
from tt_models.models.inkling2.attention import enable_attention
from tt_models.models.inkling2.cache import DecoderCache
from tt_models.models.inkling2.short_conv import ShortConvolution

if TYPE_CHECKING:
    from transformers.cache_utils import Cache
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopCausalLMOutputWithPast,
        Inkling2LoopExperts,
        Inkling2LoopForCausalLM,
    )


class RoutedExperts(nn.Module):
    """Bridge the Transformers router to TTNN's compacted expert kernel."""

    def __init__(
        self,
        source: Inkling2LoopExperts,
        place: Placement,
        weight_dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> None:
        super().__init__()
        self.mesh = place.mesh
        self.calls = 0
        self.hidden = source.hidden_dim
        self.experts = source.num_experts
        inter = source.intermediate_dim
        if self.hidden % 128 or inter % 32:
            raise ValueError(
                "TT expert weights need hidden/128 and intermediate/32 tiling"
            )
        self.op = FeedForwardOp(
            place,
            self.hidden,
            inter,
            self.experts,
            weight_dtype,
            ttnn.MathFidelity.HiFi3,
            compact_down=True,
        )
        self.gate_up = self._upload(
            gate_up_units(source.gate_up_proj.detach().bfloat16(), 1),
            memory=place.shard_memory_config(self.op.gu_tiles),
            dtype=weight_dtype,
        )
        self.down = self._upload(
            down_blocks(source.down_proj.detach().bfloat16(), 1, self.op.down_stride),
            memory=place.shard_memory_config(self.op.d_tiles),
            dtype=weight_dtype,
        )

    def _upload(
        self,
        x: torch.Tensor,
        layout: ttnn.Layout = ttnn.TILE_LAYOUT,
        memory: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
        dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> ttnn.Tensor:
        return ttnn.from_torch(
            x,
            device=self.mesh,
            dtype=dtype,
            layout=layout,
            memory_config=memory,
        )

    @override
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Use the same routing for prefill and cached decode in this bridge."""
        tokens = hidden_states.shape[0]
        padded = (tokens + 31) // 32 * 32
        k = top_k_index.shape[1]
        # The compacted prefill kernel accepts tile rows. Pad decode as well;
        # zero-weight padded tokens keep separate output slots, then get discarded.
        x = hidden_states.new_zeros(1, 1, padded, self.hidden, dtype=torch.bfloat16)
        x[0, 0, :tokens] = hidden_states
        ids = torch.arange(k).expand(padded, -1).to(torch.uint16).clone()
        weights = torch.zeros(padded, k, dtype=torch.bfloat16)
        sorted_ids, order = top_k_index.sort(dim=-1)
        ids[:tokens] = sorted_ids.to(torch.uint16)
        weights[:tokens] = top_k_weights.gather(1, order)
        encoded = torch.cat((ids, weights.view(torch.uint16)), dim=-1)
        routes = encoded.view(torch.bfloat16).reshape(1, 1, padded // 32, 32 * 2 * k)

        tt_x = self._upload(x)
        tt_routes = self._upload(routes, layout=ttnn.ROW_MAJOR_LAYOUT)
        out = routed_experts(
            self.op, tt_x, tt_routes, self.gate_up, self.down, k, inkling_swiglu=True
        )
        try:
            result = ttnn.to_torch(out).reshape(padded, self.hidden)[:tokens]
        finally:
            for tensor in (out, tt_routes, tt_x):
                tensor.deallocate(True)
        self.calls += 1
        return result.to(hidden_states.dtype)


class OutputProjection(nn.Module):
    """Project hidden states to the unpadded vocabulary on one chip."""

    def __init__(self, source: nn.Linear, mesh: ttnn.MeshDevice) -> None:
        super().__init__()
        if source.bias is not None:
            raise ValueError("Inkling's output projection must not have a bias")
        self.mesh = mesh
        self.vocab = source.out_features
        self.weight = self._upload(source.weight.detach().T)

    def _upload(self, x: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            x.bfloat16().contiguous(),
            device=self.mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    @override
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        x = self._upload(hidden.reshape(-1, hidden.shape[-1]))
        try:
            logits = ttnn.matmul(
                x, self.weight, dtype=ttnn.float32, compute_kernel_config=HIFI3
            )
            try:
                return ttnn.to_torch(logits).reshape(*hidden.shape[:-1], self.vocab)
            finally:
                logits.deallocate(True)
        finally:
            x.deallocate(True)


class HybridDecoder(nn.Module):
    """Run TT operations inside the reference text decoder.

    The supplied model is modified in place. Keep the mesh open until the decoder
    and any cache are no longer needed. Close the cache before closing the mesh.
    """

    def __init__(self, model: Inkling2LoopForCausalLM, mesh: ttnn.MeshDevice) -> None:
        super().__init__()
        if mesh.get_num_devices() != 1:
            raise ValueError("the reference bridge needs a one-chip mesh")
        self.model = model
        self.mesh = mesh
        enable_attention(model.config)
        self.place = Placement(mesh)
        experts = []
        for layer in model.model.layers:
            bridge = RoutedExperts(layer.mlp.experts, self.place)
            layer.mlp.experts = bridge
            experts.append(bridge)
            layer.post_attention_convolution = ShortConvolution(
                layer.post_attention_convolution, mesh
            )
            layer.post_mlp_convolution = ShortConvolution(
                layer.post_mlp_convolution, mesh
            )
            for projection in (layer.self_attn.k_proj, layer.self_attn.v_proj):
                if isinstance(projection.sconv, Inkling2LoopShortConvolution):
                    projection.sconv = ShortConvolution(projection.sconv, mesh)
        self.experts = experts
        model.lm_head = OutputProjection(model.lm_head, mesh)

    def paged_cache(self, max_tokens: int) -> DecoderCache:
        return DecoderCache(self.model.config, self.place, max_tokens)

    @property
    def expert_visits(self) -> int:
        return sum(experts.calls for experts in self.experts)

    @override
    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Cache | None = None,
        *,
        logits_to_keep: int = 0,
    ) -> Inkling2LoopCausalLMOutputWithPast:
        """Return logits and CPU cache. Pass 1 to project only the last token."""
        resident = cache if isinstance(cache, DecoderCache) else None
        if resident is not None:
            if resident.place is not self.place:
                raise ValueError("the paged cache belongs to another decoder")
            resident.check_request(input_ids)
        return self.model(
            input_ids=input_ids,
            cache=cache,
            use_cache=True,
            logits_to_keep=logits_to_keep,
            inkling_tt_mesh=self.mesh,
            inkling_tt_cache=resident,
        )

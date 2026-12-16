"""Static Inkling short convolutions for warm decode."""

from __future__ import annotations

from contextlib import ExitStack
from math import sqrt
from typing import TYPE_CHECKING, override

import torch
import ttnn
from torch import nn

from tt_models.common.device import HIFI3

if TYPE_CHECKING:
    from transformers.cache_utils import Cache
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopShortConvolution,
    )


class ShortConvolution(nn.Module):
    """Run the static convolution on TT and keep the reference cache on CPU."""

    def __init__(self, source: Inkling2LoopShortConvolution, mesh: ttnn.MeshDevice):
        super().__init__()
        self.source = source
        self.mesh = mesh
        self.taps = source.conv_kernel_size
        self.scale = sqrt(self.taps + 1)
        weights = source.conv1d.weight.detach().squeeze(1).T.contiguous()
        self.weights = self._upload(weights[None, None])

    def _upload(self, rows: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            rows.contiguous(),
            device=self.mesh,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    @override
    def forward(
        self,
        hidden_states: torch.Tensor,
        dynamic_input: torch.Tensor | None = None,
        cache: Cache | None = None,
        conv_mask: torch.Tensor | None = None,
        cache_offset: int = 0,
        **kwargs: object,
    ) -> torch.Tensor:
        visit = self.source.layer_idx + cache_offset
        slot = self.source.conv_idx
        if (
            cache is not None
            and hidden_states.shape[:2] == (1, 1)
            and self.source.conv1d.weight.dtype == torch.float32
            and not cache.is_recording_past(visit)
        ):
            state = cache.get_conv_state(visit, state_idx=slot)
            if state is not None:
                residual = hidden_states.float()
                current = (
                    residual if conv_mask is None else residual * conv_mask[..., None]
                )
                rows = torch.cat((state.transpose(1, 2), current), dim=1)[
                    :, -self.taps :
                ]
                result = self._convolve(rows)
                state.copy_(rows.transpose(1, 2))
                cache.increase_count(visit, slot)
                return ((result + residual) / self.scale).to(hidden_states.dtype)
        return self.source(
            hidden_states,
            dynamic_input,
            cache=cache,
            conv_mask=conv_mask,
            cache_offset=cache_offset,
            **kwargs,
        )

    def _convolve(self, rows: torch.Tensor) -> torch.Tensor:
        with ExitStack() as release:
            x = self._upload(rows[None])
            release.callback(x.deallocate, True)
            products = ttnn.multiply(x, self.weights)
            release.callback(products.deallocate, True)
            out = ttnn.sum(products, dim=-2, keepdim=True, compute_kernel_config=HIFI3)
            release.callback(out.deallocate, True)
            return ttnn.to_torch(out).squeeze(0)

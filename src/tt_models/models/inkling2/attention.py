"""TT SDPA for the reference decoder's token attention on one chip."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

import torch
import ttnn
from torch import nn
from torch.nn import functional
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.modeling_utils import AttentionInterface
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopTextConfig,
    eager_attention_forward,
)

from tt_models.common.device import HIFI3

if TYPE_CHECKING:
    from tt_models.models.inkling2.cache import DecoderCache

BACKEND = "inkling2_tt"


def enable_attention(config: Inkling2LoopTextConfig) -> None:
    AttentionInterface.register(BACKEND, sequence_attention)
    AttentionMaskInterface.register(BACKEND, eager_mask)
    config._attn_implementation = BACKEND  # noqa: SLF001


def sequence_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    *,
    inkling_tt_mesh: ttnn.MeshDevice | None = None,
    inkling_tt_cache: DecoderCache | None = None,
    **kwargs: object,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if sinks is None:
        # Loop and block residual attention operate on block summaries on CPU.
        return eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout,
            position_bias,
            sinks,
            **kwargs,
        )
    if module.training or dropout or position_bias is None or inkling_tt_mesh is None:
        raise ValueError("TT token attention needs an inference mesh and position bias")

    q, k = query.shape[-2], key.shape[-2]
    qt, kt = (q + 31) // 32 * 32, (k + 32) // 32 * 32
    mask = position_bias
    if attention_mask is not None:
        mask = mask + attention_mask
    grid = inkling_tt_mesh.compute_with_storage_grid_size()
    program = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        q_chunk_size=32,
        k_chunk_size=32,
        exp_approx_mode=False,
    )
    if inkling_tt_cache is not None:
        got = inkling_tt_cache.decode(query, key, value, mask, sinks, scaling, program)
        if got is not None:
            return got, None
    # A zero key/value and a per-query mask entry implement the dynamic sink.
    # All other padded keys stay masked. Give padded queries one valid sink
    # so their softmax remains finite before the output is cropped.
    mask = torch.cat((mask, sinks), dim=-1)
    mask = functional.pad(mask, (0, kt - k - 1, 0, qt - q), value=-torch.inf)
    mask[..., q:, k] = 0

    with ExitStack() as release:

        def upload(x: torch.Tensor) -> ttnn.Tensor:
            t = ttnn.from_torch(
                x.bfloat16().contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=inkling_tt_mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            release.callback(t.deallocate, True)
            return t

        out = ttnn.transformer.scaled_dot_product_attention(
            upload(functional.pad(query, (0, 0, 0, qt - q))),
            upload(functional.pad(key, (0, 0, 0, kt - k))),
            upload(functional.pad(value, (0, 0, 0, kt - k))),
            attn_mask=upload(mask),
            is_causal=False,
            scale=scaling,
            program_config=program,
            compute_kernel_config=HIFI3,
        )
        release.callback(out.deallocate, True)
        y = ttnn.to_torch(out)[..., :q, :].transpose(1, 2).contiguous()
    return y.to(query.dtype), None

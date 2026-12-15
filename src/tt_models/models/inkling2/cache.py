"""Resident TT KV for batch-one global attention in the reference decoder."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import torch
import ttnn
from torch.nn import functional
from transformers.cache_utils import DynamicCache

from tt_models.common.device import HIFI3
from tt_models.common.ops.heads import heads_memory_config

if TYPE_CHECKING:
    from transformers.models.inkling2_loop.configuration_inkling2_loop import (
        Inkling2LoopTextConfig,
    )

    from tt_models.common.ops.placement import Placement


@dataclass
class LayerPages:
    key: ttnn.Tensor
    value: ttnn.Tensor
    tokens: int


class DecoderCache(DynamicCache):
    """Keep global K/V on TT for sequential decode, alongside the reference cache.

    This bridge still needs the CPU cache for Transformers. It uploads history
    once per visited global layer and uploads only new rows after that.
    """

    def __init__(
        self, config: Inkling2LoopTextConfig, place: Placement, max_tokens: int
    ) -> None:
        super().__init__(config=config)
        if max_tokens <= 0:
            raise ValueError("global KV cache capacity must be positive")
        self.place = place
        self.max_tokens = max_tokens
        self.pages = (max_tokens + 32) // 32
        self.active = -1
        self.closed = False
        self.blocks: dict[int, LayerPages] = {}
        self.release = ExitStack()
        self.table = self._index(torch.arange(self.pages, dtype=torch.int32)[None])
        self.release.callback(self.table.deallocate, True)

    def close(self) -> None:
        self.closed = True
        self.release.close()
        self.blocks.clear()

    def check_request(self, ids: torch.Tensor) -> None:
        if self.closed:
            raise ValueError("the resident global cache is closed")
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError("the resident global cache needs batch size 1")
        cached = self.get_seq_length()
        if cached + ids.shape[1] > self.max_tokens:
            raise ValueError("the resident global cache is full")
        if cached and ids.shape[1] != 1:
            raise ValueError("the resident global cache requires sequential decode")

    @override
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: object,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.closed:
            raise ValueError("the resident global cache is closed")
        # HF already includes the loop-pass offset in this index.
        self.active = layer_idx
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    def _index(self, x: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.int32, device=self.place.mesh
        )

    def _put(
        self, x: torch.Tensor, memory: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG
    ) -> ttnn.Tensor:
        return ttnn.from_torch(
            x.bfloat16().contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=memory,
            device=self.place.mesh,
        )

    def _init_pages(self, x: torch.Tensor) -> ttnn.Tensor:
        _, heads, tokens, dim = x.shape
        # Logical row 0 always supplies a zero key/value for the dynamic sink.
        x = functional.pad(x, (0, 0, 1, self.pages * 32 - tokens - 1))
        out = self._put(x.reshape(heads, self.pages, 32, dim).transpose(0, 1))
        self.release.callback(out.deallocate, True)
        return out

    def decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor,
        sinks: torch.Tensor,
        scaling: float,
        program: ttnn.SDPAProgramConfig,
    ) -> torch.Tensor | None:
        if query.shape[-2] != 1 or self.active < 0 or self.is_sliding[self.active]:
            return None
        if query.shape[0] != 1:
            raise ValueError("the resident global cache needs batch size 1")
        tokens = key.shape[-2]
        if tokens > self.max_tokens:
            raise ValueError("the resident global cache is full")

        # This stock decode op adds the bias before its fused QK scale.
        mask = torch.cat((sinks, mask), dim=-1) / scaling
        mask = functional.pad(mask, (0, self.pages * 32 - tokens - 1), value=-torch.inf)
        mask = mask.transpose(1, 2)
        with ExitStack() as release:
            layer = self.blocks.get(self.active)
            if layer is None:
                layer = LayerPages(
                    self._init_pages(key), self._init_pages(value), tokens
                )
                self.blocks[self.active] = layer
            else:
                if tokens != layer.tokens + 1:
                    raise ValueError(
                        "the resident global cache requires sequential decode"
                    )
                position = self._index(torch.tensor([tokens], dtype=torch.int32))
                release.callback(position.deallocate, True)
                memory = heads_memory_config(self.place, 1, key.shape[-1])
                for cache, state in ((layer.key, key), (layer.value, value)):
                    row = self._put(state[..., -1:, :].transpose(1, 2), memory)
                    release.callback(row.deallocate, True)
                    ttnn.experimental.paged_update_cache(
                        cache, row, update_idxs_tensor=position, page_table=self.table
                    )
                layer.tokens = tokens

            q = self._put(query.transpose(1, 2))
            release.callback(q.deallocate, True)
            bias = self._put(mask)
            release.callback(bias.deallocate, True)
            out = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q,
                layer.key,
                layer.value,
                is_causal=False,
                attn_mask=bias,
                page_table_tensor=self.table,
                scale=scaling,
                program_config=program,
                compute_kernel_config=HIFI3,
            )
            release.callback(out.deallocate, True)
            return ttnn.to_torch(out)[..., : query.shape[1], :].to(query.dtype)

"""Resident TT KV for batch-one attention in the reference decoder."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import torch
import ttnn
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
    """Keep K/V on TT for sequential decode, alongside the reference cache.

    This bridge still needs the CPU cache for Transformers. It uploads history
    once per visited layer. Sliding visits then overwrite rows in a fixed ring.
    """

    def __init__(
        self, config: Inkling2LoopTextConfig, place: Placement, max_tokens: int
    ) -> None:
        super().__init__(config=config)
        if max_tokens <= 0:
            raise ValueError("KV cache capacity must be positive")
        self.place = place
        self.max_tokens = max_tokens
        self.window = min(config.sliding_window_size, max_tokens)
        self.active = -1
        self.closed = False
        self.blocks: dict[int, LayerPages] = {}
        self.release = ExitStack()
        self.tables: dict[int, ttnn.Tensor] = {}

    def close(self) -> None:
        self.closed = True
        self.release.close()
        self.blocks.clear()
        self.tables.clear()

    def check_request(self, ids: torch.Tensor) -> None:
        if self.closed:
            raise ValueError("the resident KV cache is closed")
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError("the resident KV cache needs batch size 1")
        cached = self.get_seq_length()
        if cached + ids.shape[1] > self.max_tokens:
            raise ValueError("the resident KV cache is full")
        if cached and ids.shape[1] != 1:
            raise ValueError("the resident KV cache requires sequential decode")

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
            raise ValueError("the resident KV cache is closed")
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

    def _table(self, pages: int) -> ttnn.Tensor:
        table = self.tables.get(pages)
        if table is None:
            table = self._index(torch.arange(pages, dtype=torch.int32)[None])
            self.release.callback(table.deallocate, True)
            self.tables[pages] = table
        return table

    def _init_pages(
        self, x: torch.Tensor, pages: int, slots: torch.Tensor
    ) -> ttnn.Tensor:
        _, heads, _, dim = x.shape
        state = x.new_zeros(heads, pages * 32, dim)
        state.index_copy_(1, slots, x.squeeze(0))
        out = self._put(state.reshape(heads, pages, 32, dim).transpose(0, 1))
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
        if query.shape[-2] != 1 or self.active < 0:
            return None
        if query.shape[0] != 1:
            raise ValueError("the resident KV cache needs batch size 1")
        tokens = self.get_seq_length(layer_idx=self.active)
        if tokens > self.max_tokens:
            raise ValueError("the resident KV cache is full")
        capacity = self.window if self.is_sliding[self.active] else self.max_tokens
        pages = (capacity + 32) // 32
        table = self._table(pages)

        # Row 0 is a permanent zero key/value for the dynamic sink. Reorder the
        # mask rather than moving previously cached K/V rows as the ring wraps.
        slots = torch.arange(tokens - key.shape[-2], tokens) % capacity + 1
        bias_rows = mask.new_full((*mask.shape[:-1], pages * 32), -torch.inf)
        bias_rows[..., :1] = sinks
        bias_rows.index_copy_(-1, slots, mask)
        # The pinned decode kernel applies its QK scale to the mask as well.
        bias_rows = bias_rows.transpose(1, 2) / scaling
        with ExitStack() as release:
            layer = self.blocks.get(self.active)
            if layer is None:
                layer = LayerPages(
                    self._init_pages(key, pages, slots),
                    self._init_pages(value, pages, slots),
                    tokens,
                )
                self.blocks[self.active] = layer
            else:
                if tokens != layer.tokens + 1:
                    raise ValueError("the resident KV cache requires sequential decode")
                position = self._index(slots[-1:].to(torch.int32))
                release.callback(position.deallocate, True)
                memory = heads_memory_config(self.place, 1, key.shape[-1])
                for cache, state in ((layer.key, key), (layer.value, value)):
                    row = self._put(state[..., -1:, :].transpose(1, 2), memory)
                    release.callback(row.deallocate, True)
                    ttnn.experimental.paged_update_cache(
                        cache, row, update_idxs_tensor=position, page_table=table
                    )
                layer.tokens = tokens

            q = self._put(query.transpose(1, 2))
            release.callback(q.deallocate, True)
            bias = self._put(bias_rows)
            release.callback(bias.deallocate, True)
            out = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q,
                layer.key,
                layer.value,
                is_causal=False,
                attn_mask=bias,
                page_table_tensor=table,
                scale=scaling,
                program_config=program,
                compute_kernel_config=HIFI3,
            )
            release.callback(out.deallocate, True)
            return ttnn.to_torch(out)[..., : query.shape[1], :].to(query.dtype)

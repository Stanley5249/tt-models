"""Reuse complete QSA groups across decoder steps and verify rows."""

from types import MethodType
from typing import TYPE_CHECKING, Any, cast

import torch
from transformers.cache_utils import (
    DynamicCache,
    DynamicIndexedLayer,
    LinearAttentionLayer,
)
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.modeling_utils import AttentionInterface
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextQSAIndexer,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

if TYPE_CHECKING:
    from tt_models.models.qwen4.device_qsa import DeviceQSA, QSAPages


def _append_rows(
    buffer: torch.Tensor | None, length: int, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    end = length + rows.shape[-2]
    if buffer is None or end > buffer.size(-2):
        # Bound unused capacity per request so the host cache pool has a
        # predictable footprint even with several long requests active.
        stride = 128 if end < 1024 else 1024
        capacity = ((end + stride - 1) // stride) * stride
        grown = rows.new_empty((*rows.shape[:-2], capacity, rows.size(-1)))
        if buffer is not None:
            grown[..., :length, :].copy_(buffer[..., :length, :])
        buffer = grown
    buffer[..., length:end, :].copy_(rows)
    return buffer, buffer[..., :end, :]


class _GroupedKeys(DynamicIndexedLayer):
    def __init__(self):
        super().__init__()
        self.pooled: torch.Tensor | None = None
        self.group_size = 1

        self._key_buffer: torch.Tensor | None = None
        self._value_buffer: torch.Tensor | None = None
        self._index_buffer: torch.Tensor | None = None
        self._pooled_buffer: torch.Tensor | None = None

    def update(self, key_states, value_states, *args, **kwargs):
        del args, kwargs
        length = self.get_seq_length()
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self._key_buffer, self.keys = _append_rows(self._key_buffer, length, key_states)
        self._value_buffer, self.values = _append_rows(
            self._value_buffer, length, value_states
        )
        return self.keys, self.values

    def update_indexer(self, indexer_key_states):
        if not self.is_indexer_initialized:
            self.lazy_initialization_indexer(indexer_key_states)
        length = (
            self.indexer_keys.size(-2)
            if self.indexer_keys is not None and self.indexer_keys.ndim > 1
            else 0
        )
        self._index_buffer, self.indexer_keys = _append_rows(
            self._index_buffer, length, indexer_key_states
        )
        return self.indexer_keys

    def update_pooled(self, rows):
        length = self.pooled.size(-2) if self.pooled is not None else 0
        self._pooled_buffer, self.pooled = _append_rows(
            self._pooled_buffer, length, rows
        )
        return self.pooled

    def reset(self) -> None:
        super().reset()
        self._key_buffer = self._value_buffer = self._index_buffer = (
            self._pooled_buffer
        ) = self.pooled = None

    def crop(self, tokens_to_remove: int) -> None:
        super().crop(tokens_to_remove)
        if self.pooled is not None and self.indexer_keys is not None:
            self.pooled = self.pooled[
                :, : self.indexer_keys.shape[1] // self.group_size
            ]


class DeviceQSACache(_GroupedKeys):
    """Keep host prefill and append device-written rows when returning to it."""

    def __init__(self):
        super().__init__()
        self.pages: QSAPages | None = None

    def get_seq_length(self) -> int:
        return self.pages.length if self.pages is not None else super().get_seq_length()

    def crop(self, tokens_to_remove: int) -> None:
        if self.pages is None:
            super().crop(tokens_to_remove)
        elif tokens_to_remove < 0:
            if self.pages.length + tokens_to_remove < super().get_seq_length():
                raise ValueError("QSA cannot reject its host prefill")
            self.pages.length += tokens_to_remove
            if self.indexer_position_ids is not None:
                self.indexer_position_ids = self.indexer_position_ids[
                    ..., :tokens_to_remove
                ]
        elif tokens_to_remove != 0:
            raise ValueError("QSA rollback requires a nonpositive token count")

    def reset(self) -> None:
        self.pages = None
        super().reset()

    def restore_host(self, device: "DeviceQSA") -> None:
        """Download only committed rows from the decode run."""
        assert self.pages is not None
        start = super().get_seq_length()
        tail = (
            device.download_tail(self.pages, start)
            if self.pages.length > start
            else None
        )
        self.pages = None
        if tail is not None:
            keys, values, raw = tail
            self.update(keys, values)
            self.update_indexer(raw)


def new_cache(config, device_qsa_layers=()) -> DynamicCache:
    cache = DynamicCache(config=config)
    for idx, layer in enumerate(cache.layers):
        if isinstance(layer, DynamicIndexedLayer):
            cache.layers[idx] = (
                DeviceQSACache() if idx in device_qsa_layers else _GroupedKeys()
            )
        elif isinstance(layer, LinearAttentionLayer) and idx + 1 not in (
            config.ple_layer_ids or []
        ):
            # Transformers 5.25 reserves three convolution histories for every
            # GDN layer. Only the PLE layer fills all three before cache cropping.
            cache.layers[idx] = LinearAttentionLayer(number_of_states=1)
    return cache


def qsa_indexer_forward(
    indexer: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor,
    cache: DynamicCache | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    batch, seq, _ = hidden_states.shape
    dim = indexer.index_head_dim
    ratio = indexer.compress_ratio
    cos, sin = position_embeddings
    qk = indexer.index_qk_proj(hidden_states)
    q, raw = qk.split((indexer.index_n_heads * dim, dim), dim=-1)
    layer = None
    if cache is not None:
        raw = cache.update_indexer(raw, indexer.layer_idx)
        layer = cache.layers[indexer.layer_idx]

    visible = (
        attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
    )
    length = raw.shape[1]
    if length // ratio <= indexer.block_topk:
        return visible

    q = indexer.q_layernorm(q.reshape(batch, seq, indexer.index_n_heads, dim))
    q = cast(
        "torch.Tensor",
        apply_rotary_pos_emb(q, cos=cos[:, -seq:], sin=sin[:, -seq:], unsqueeze_dim=2),
    )
    positions = torch.arange(length, device=raw.device)
    counts = positions[-seq:] + 1
    causal = positions <= positions[-seq:, None]
    if not torch.equal(visible, causal.expand(batch, 1, seq, length)):
        # The upstream path also handles masks with padding and discontinuities.
        return indexer._select_tokens(  # noqa: SLF001 - preserve upstream mask semantics
            hidden_states, q, raw, cos, sin, attention_mask, **kwargs
        )

    groups = length // ratio
    pooled = layer.pooled if isinstance(layer, _GroupedKeys) else None
    start = 0 if pooled is None else pooled.size(1)
    if start < groups:
        keys = raw[:, start * ratio : groups * ratio].reshape(
            batch, groups - start, ratio, dim
        )
        keys = indexer.k_layernorm(keys.float().mean(dim=2).to(raw.dtype))
        block = slice(start * ratio, groups * ratio, ratio)
        keys = cast(
            "torch.Tensor",
            apply_rotary_pos_emb(
                keys.unsqueeze(2), cos=cos[:, block], sin=sin[:, block], unsqueeze_dim=2
            ),
        )
        keys = keys.squeeze(2).float()
        if isinstance(layer, _GroupedKeys):
            layer.group_size = ratio
            pooled = layer.update_pooled(keys)
        else:
            pooled = keys
    assert pooled is not None
    scores = (q.float() @ pooled[:, None].transpose(-1, -2)).relu_().sum(dim=-2)
    mask = torch.zeros_like(visible)
    offsets = torch.arange(ratio, device=raw.device)
    # Slice before topk, as the upstream selector does. This also preserves the
    # tie break for blocks whose heads all scored zero.
    for row, count in enumerate(counts.tolist()):
        complete = count // ratio
        if complete <= indexer.block_topk:
            mask[:, :, row, :count] = True
        else:
            chosen = scores[:, row, :complete].topk(indexer.block_topk).indices
            tokens = (chosen[..., None] * ratio + offsets).flatten(1)
            mask[:, 0, row].scatter_(1, tokens, True)
            mask[:, :, row, complete * ratio : count] = True
    return mask


def install_qsa_fast_path(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, Qwen4ExpTextQSAIndexer):
            module.forward = MethodType(qsa_indexer_forward, module)


def sparse_attention(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    **kwargs,
):
    """Gather the selected keys for long context, preserving GQA head grouping."""
    budget = module.indexer.token_budget + module.indexer.compress_ratio - 1
    if attention_mask is None or key.shape[-2] <= budget:
        return eager_attention_forward(
            module, query, key, value, attention_mask, scaling, **kwargs
        )

    batches = []
    for b, mask in enumerate(attention_mask[:, 0]):
        outputs = []
        for row, visible in enumerate(mask):
            ids = torch.where(visible == 0)[0]
            if not ids.numel():
                return eager_attention_forward(
                    module, query, key, value, attention_mask, scaling, **kwargs
                )
            q = query[b, :, row].reshape(key.shape[1], -1, query.shape[-1])
            k = key[b].index_select(1, ids)
            v = value[b].index_select(1, ids)
            probs = ((q @ k.transpose(-1, -2)) * scaling).softmax(
                dim=-1, dtype=torch.float32
            )
            outputs.append((probs.to(q.dtype) @ v).reshape(query.shape[1], -1))
        batches.append(torch.stack(outputs))
    return torch.stack(batches), None


ATTENTION = "tt-qwen4-qsa"
AttentionInterface.register(ATTENTION, sparse_attention)
AttentionMaskInterface.register(ATTENTION, eager_mask)

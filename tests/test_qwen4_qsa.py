"""Check cached QSA grouping against the installed Transformers indexer."""

import torch
from transformers.cache_utils import DynamicCache, DynamicIndexedLayer
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextAttention,
    Qwen4ExpTextQSAIndexer,
    eager_attention_forward,
)

from tt_models.models.qwen4.qsa import new_cache, qsa_indexer_forward, sparse_attention


def test_dense_fast_path_matches_installed_transformers_indexer_and_cache():
    torch.manual_seed(13)
    config = Qwen4ExpTextConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["indexed_attention"],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=4,
    )
    reference = Qwen4ExpTextQSAIndexer(config, 0).eval()
    fast = Qwen4ExpTextQSAIndexer(config, 0).eval()
    fast.load_state_dict(reference.state_dict())
    reference_cache = DynamicCache(config=config)
    fast_cache = new_cache(config)
    hidden = torch.randn(1, 15, 16)
    keys = torch.randn(1, 1, 15, 8)
    values = torch.randn_like(keys)
    phase = (
        torch.arange(15).float()[None, :, None]
        * torch.linspace(0.02, 0.2, 4)[None, None, :]
    )
    cos, sin = phase.cos(), phase.sin()
    offset = 0
    for width in (2, 5, 6, -1, 2):
        if width < 0:
            fast_cache.crop(width)
            reference_cache.crop(width)
            offset += width
            continue
        end = offset + width
        mask = torch.ones(1, 1, width, end, dtype=torch.bool).tril(diagonal=end - width)
        embeddings = (cos[:, :end], sin[:, :end])
        ref_k, ref_v = reference_cache.update(
            keys[..., offset:end, :], values[..., offset:end, :], 0
        )
        fast_k, fast_v = fast_cache.update(
            keys[..., offset:end, :], values[..., offset:end, :], 0
        )
        torch.testing.assert_close(fast_k, ref_k)
        torch.testing.assert_close(fast_v, ref_v)
        expected = reference(hidden[:, offset:end], embeddings, mask, reference_cache)
        actual = qsa_indexer_forward(
            fast, hidden[:, offset:end], embeddings, mask, fast_cache
        )
        torch.testing.assert_close(actual, expected)
        fast_layer, ref_layer = fast_cache.layers[0], reference_cache.layers[0]
        assert isinstance(fast_layer, DynamicIndexedLayer)
        assert isinstance(ref_layer, DynamicIndexedLayer)
        torch.testing.assert_close(fast_layer.indexer_keys, ref_layer.indexer_keys)
        offset = end


def test_sparse_attention_matches_eager_gqa():
    torch.manual_seed(6)
    config = Qwen4ExpTextConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["indexed_attention"],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=4,
    )
    attention = Qwen4ExpTextAttention(config, 0).eval()
    q = torch.randn(1, 4, 3, 8, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 20, 8, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    mask = torch.full((1, 1, 3, 20), torch.finfo(q.dtype).min, dtype=q.dtype)
    mask[..., ::2] = 0
    mask[..., -1, 3] = 0
    expected, _ = eager_attention_forward(attention, q, k, v, mask, attention.scaling)
    actual, _ = sparse_attention(attention, q, k, v, mask, attention.scaling)
    torch.testing.assert_close(actual, expected)

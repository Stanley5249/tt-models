"""Check a runnable hybrid Inkling text decoder on one simulated Wormhole."""

import logging
from copy import deepcopy

import pytest
import torch
import ttnn
from transformers import Inkling2LoopForCausalLM
from transformers.models.inkling2_loop.configuration_inkling2_loop import (
    Inkling2LoopTextConfig,
)

from tt_models.models.inkling2.hybrid_decoder import HybridDecoder


def tiny_config() -> Inkling2LoopTextConfig:
    """Keep a local/global mix, two recurrent layers and three passes."""
    config = Inkling2LoopTextConfig(
        hidden_size=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        vocab_size=128,
        unpadded_vocab_size=127,
        final_logit_softcapping=0.75,
        num_hidden_layers=6,
        layer_types=[
            "hybrid_sliding",
            "hybrid",
            "hybrid_sliding",
            "hybrid",
            "hybrid_sliding",
            "hybrid",
        ],
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        loop_gate_rank=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=32,
        sliding_window_size=8,
        eos_token_id=126,
    )
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    return config


logger = logging.getLogger(__name__)


def check_logits(actual: torch.Tensor, reference: torch.Tensor, stage: str) -> None:
    delta = (actual - reference).abs()
    log_ref = torch.log_softmax(reference.double(), dim=-1)
    log_actual = torch.log_softmax(actual.double(), dim=-1)
    kl = (log_ref.exp() * (log_ref - log_actual)).sum(dim=-1)
    logger.info(
        "%s: max |Δlogit| %.6f, mean KL %.8f, top-1 %d/%d",
        stage,
        delta.max().item(),
        kl.mean().item(),
        torch.count_nonzero(actual.argmax(dim=-1) == reference.argmax(dim=-1)).item(),
        actual.shape[1],
    )
    torch.testing.assert_close(actual, reference, rtol=0.01, atol=0.004)
    assert torch.equal(actual.argmax(dim=-1), reference.argmax(dim=-1))


@pytest.mark.device
@pytest.mark.parametrize("prefill", [6, 34])
def test_hybrid_inkling_prefill_decode_logits(
    monkeypatch: pytest.MonkeyPatch, prefill: int
) -> None:
    torch.manual_seed(31)
    cfg = tiny_config()
    reference = Inkling2LoopForCausalLM(cfg).eval()
    inputs = torch.tensor([[16, 7, 83, 8, 19, 64, 100, 42, 65, 30]])
    if prefill > 6:
        inputs = torch.randint(
            0, 127, (1, prefill + 4), generator=torch.Generator().manual_seed(97)
        )
    attended = []
    paged = []
    pages_seen = []
    updated = []
    written_slots = []
    conv_sums = []
    projected_rows = []
    matmul = ttnn.matmul
    sdpa = ttnn.transformer.scaled_dot_product_attention
    decode = ttnn.transformer.paged_scaled_dot_product_attention_decode
    update = ttnn.experimental.paged_update_cache
    reduce_sum = ttnn.sum

    def track_paged(
        q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, **kwargs: object
    ) -> ttnn.Tensor:
        paged.append((k.buffer_address(), v.buffer_address()))
        pages_seen.append(k.shape[0])
        return decode(q, k, v, **kwargs)

    def track_update(
        cache: ttnn.Tensor,
        row: ttnn.Tensor,
        *,
        update_idxs_tensor: ttnn.Tensor,
        **kwargs: object,
    ) -> None:
        updated.append(cache.buffer_address())
        written_slots.append(int(ttnn.to_torch(update_idxs_tensor).item()))
        update(cache, row, update_idxs_tensor=update_idxs_tensor, **kwargs)

    def track_attention(
        q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, **kwargs: object
    ) -> ttnn.Tensor:
        attended.append((q.shape[1], k.shape[1]))
        return sdpa(q, k, v, **kwargs)

    def track_conv(x: ttnn.Tensor, **kwargs: object) -> ttnn.Tensor:
        conv_sums.append((x.shape[-2], x.shape[-1], x.dtype))
        return reduce_sum(x, **kwargs)

    def track_projection(
        x: ttnn.Tensor, weight: ttnn.Tensor, **kwargs: object
    ) -> ttnn.Tensor:
        projected_rows.append(x.shape[0])
        return matmul(x, weight, **kwargs)

    monkeypatch.setattr(ttnn, "matmul", track_projection)
    monkeypatch.setattr(ttnn, "sum", track_conv)
    monkeypatch.setattr(
        ttnn.transformer, "scaled_dot_product_attention", track_attention
    )
    monkeypatch.setattr(
        ttnn.transformer, "paged_scaled_dot_product_attention_decode", track_paged
    )
    monkeypatch.setattr(ttnn.experimental, "paged_update_cache", track_update)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    cache = None
    try:
        decoder = HybridDecoder(deepcopy(reference), mesh).eval()
        cache = decoder.paged_cache(prefill + 4)
        with torch.inference_mode():
            ref = reference(input_ids=inputs[:, :prefill], use_cache=True)
            got = decoder(inputs[:, :prefill], cache)
            assert got.logits.shape == (1, prefill, 127)
            check_logits(got.logits, ref.logits, "prefill")
            last = decoder(inputs[:, :prefill], logits_to_keep=1)
            check_logits(last.logits, ref.logits[:, -1:], "last prefill logit")
            for col in range(prefill, inputs.shape[1]):
                token = inputs[:, col : col + 1]
                ref = reference(input_ids=token, cache=ref.cache, use_cache=True)
                got = decoder(token, got.cache)
                check_logits(got.logits, ref.logits, f"decode {col - prefill + 1}")
            with pytest.raises(ValueError, match="resident KV cache is full"):
                decoder(inputs[:, :1], got.cache)
        logger.info(
            "%d TT visits; cached tokens %d",
            decoder.expert_visits,
            got.cache.get_seq_length(),
        )
        assert decoder.expert_visits == 60  # 10 visits per forward, six forwards
        assert len(paged) == 40
        assert len(set(paged)) == 10
        assert paged[:10] * 4 == paged
        assert updated == [address for pair in paged[10:] for address in pair]
        assert attended == [(4, 2)] * 20  # Only the two prefills use unpaged SDPA.
        window = cfg.sliding_window_size
        assert (
            sorted(pages_seen[:10])
            == [(window + 32) // 32] * 5 + [(prefill + 4 + 32) // 32] * 5
        )
        for decode_step, total in enumerate(range(prefill + 2, prefill + 5)):
            start = decode_step * 20
            sliding_slot = (total - 1) % window + 1
            assert (
                sorted(written_slots[start : start + 20])
                == [sliding_slot] * 10 + [total] * 10
            )
        assert projected_rows == [prefill, 1, 1, 1, 1, 1]
        # Each of ten visits has post-attention/MLP convolution; five sliding
        # visits also have static K/V convolution. Full-attention K/V is dynamic.
        assert conv_sums.count((4, 128, ttnn.float32)) == 80
        assert conv_sums.count((4, 64, ttnn.float32)) == 40
        assert len(conv_sums) == 120
        assert len(got.cache.layers) == len(ref.cache.layers) == 10
        assert (
            got.cache.get_seq_length() == ref.cache.get_seq_length() == inputs.shape[1]
        )
    finally:
        if cache is not None:
            cache.close()
        ttnn.close_mesh_device(mesh)

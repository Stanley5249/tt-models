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
        unpadded_vocab_size=128,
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
        eos_token_id=127,
    )
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    return config


logger = logging.getLogger(__name__)


def check_logits(actual: torch.Tensor, reference: torch.Tensor, stage: str) -> None:
    delta = (actual - reference).abs()
    log_ref = torch.log_softmax(reference.float(), dim=-1)
    log_actual = torch.log_softmax(actual.float(), dim=-1)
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
def test_hybrid_inkling_prefill_decode_logits() -> None:
    torch.manual_seed(31)
    cfg = tiny_config()
    reference = Inkling2LoopForCausalLM(cfg).eval()
    inputs = torch.tensor([[16, 7, 83, 8, 19, 64, 100, 42, 65, 30]])
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        decoder = HybridDecoder(deepcopy(reference), mesh).eval()
        with torch.inference_mode():
            ref = reference(input_ids=inputs[:, :6], use_cache=True)
            got = decoder(inputs[:, :6])
            check_logits(got.logits, ref.logits, "prefill")
            for col in range(6, 10):
                token = inputs[:, col : col + 1]
                ref = reference(input_ids=token, cache=ref.cache, use_cache=True)
                got = decoder(token, got.cache)
                check_logits(got.logits, ref.logits, f"decode {col - 5}")
        logger.info(
            "%d TT visits; cached tokens %d",
            decoder.expert_visits,
            got.cache.get_seq_length(),
        )
        assert decoder.expert_visits == 50  # 10 visits per forward, five forwards
        assert len(got.cache.layers) == len(ref.cache.layers) == 10
        assert (
            got.cache.get_seq_length() == ref.cache.get_seq_length() == inputs.shape[1]
        )
    finally:
        ttnn.close_mesh_device(mesh)

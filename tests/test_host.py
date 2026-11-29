"""Host-only checks of the pure helpers: KV groups, prefill padding, sampler words."""

import pytest
import torch

from tt_models.models.gemma4.kv_cache import kv_groups
from tt_models.models.gemma4.model import PIECE_ROWS, TILE, padded_length
from tt_models.models.gemma4.ops.sampling import (
    MAX_TOP_K,
    PARAMS,
    sample_host,
    sampling_params,
    uniform,
)


def test_kv_groups_gemma4():
    # 25 sliding and 5 global layers: 5 sliding groups of 5 and 1 global group, as vLLM
    # forms them.
    types = (["sliding_attention"] * 5 + ["full_attention"]) * 5
    groups = kv_groups(types)
    assert sorted(set(groups)) == list(range(6))
    assert all(groups[i] == 5 for i, t in enumerate(types) if t == "full_attention")
    assert all(groups.count(g) == 5 for g in range(6))


def test_padded_length():
    assert padded_length(1) == TILE
    assert padded_length(TILE + 1) == PIECE_ROWS
    assert padded_length(1, alone=False) == PIECE_ROWS
    assert padded_length(1000) == 1024


def test_sampling_params_words():
    words = sampling_params(
        4,
        [0.0, 0.5, 1.0, 1.0],
        [1, 64, 8, 2],
        [1.0, 0.9, 1.0, 1.0],
        [None, 3, 2**64 - 1, None],
    )
    assert words.shape == (4, PARAMS)
    assert torch.all(words[0] == 0)  # greedy rows carry no parameters
    assert words[1, 1] == 64
    assert words[1, 3] == 3
    assert words[1, 4] == 0
    assert words[2, 3] == -1
    assert words[2, 4] == -1
    with pytest.raises(ValueError, match="top_k"):
        sampling_params(1, [1.0], [MAX_TOP_K + 1], [1.0], [0])


def test_host_sampler_is_seeded_by_position():
    logits = torch.randn(1000)
    a = sample_host(logits, 1.0, 64, 0.95, 7, 100)
    assert a == sample_host(logits, 1.0, 64, 0.95, 7, 100)
    assert 0.0 <= uniform(7, 100) < 1.0
    assert uniform(7, 100) != uniform(7, 101)
    assert sample_host(logits, 0.0, 64, 0.95, 7, 100) == int(logits.argmax())

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import torch
from safetensors.torch import save_file

from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.ple import HostPLE

if TYPE_CHECKING:
    from pathlib import Path


def _snapshot(root: Path):
    config = {
        "ple_layer_ids": [2],
        "heads_per_ngram": 2,
        "ngram_size": 3,
        "ple_embed_dim": 16,
        "split_ngram_parts": 2,
        "eos_token_id": 29,
    }
    (root / "config.json").write_text(json.dumps({"text_config": config}))
    prefix = "model.language_model.layers.1.ple.ple_embedding."
    generator = torch.Generator().manual_seed(29)
    table = torch.randn((64, 4), generator=generator).bfloat16()
    table[0] = 0
    groups = [
        {
            "ngram_embedding.shard_1.weight": table[17:],
            "ngram_heads_offsets": torch.tensor([0, 5, 12, 23]),
        },
        {
            "ngram_embedding.shard_0.weight": table[:17],
            "ngram_heads_vocab_sizes": torch.tensor([5, 7, 11, 13]),
            "layer_multipliers": torch.tensor([7, 17, 23]),
        },
    ]
    weight_map = {}
    for i, group in enumerate(groups):
        name = f"weights-{i}.safetensors"
        save_file({prefix + k: v for k, v in group.items()}, root / name)
        weight_map.update({prefix + k: name for k in group})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    return table


@pytest.mark.filterwarnings("error:The given NumPy array is not writable")
def test_mapped_writes_stay_private(tmp_path: Path):
    table = _snapshot(tmp_path)
    weights = Weights(tmp_path)
    name = (
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    )
    path, *_ = weights.region(name)
    path.chmod(0o444)
    original = path.read_bytes()
    mapped = weights.tensor(name)
    mapped[0].fill_(1)
    assert mapped[0].eq(1).all()
    assert path.read_bytes() == original
    torch.testing.assert_close(weights.tensor(name), table[:17], rtol=0, atol=0)


def test_ple_lookup_chunks_and_rollback(tmp_path: Path):
    table = _snapshot(tmp_path)
    ple = HostPLE(tmp_path)
    tokens = torch.tensor([[1, 3, 29, 5, 4, 17, 20], [29, 2, 9, 11, 4, 29, 29]])
    expected_ids = []
    for seq in tokens.tolist():
        first = second = 29
        rows = []
        for token in seq:
            bi = (token * 7) ^ (first * 17)
            tri = bi ^ (second * 23)
            rows.append([bi % 5, 5 + bi % 7, 12 + tri % 11, 23 + tri % 13])
            second, first = (29, 29) if token == 29 else (first, token)
        expected_ids.append(rows)
    ids = torch.tensor(expected_ids)
    torch.testing.assert_close(torch.from_numpy(ple.row_ids(tokens)), ids)
    expected = table[ids]
    out = ple.lookup(tokens)
    torch.testing.assert_close(out, expected.flatten(-2), rtol=0, atol=0)
    # One speculative branch consumed an EOS. Resuming the other branch uses
    # the two IDs at the committed boundary and only that sequence's PLE rows.
    ple.lookup(torch.full((2, 3), 29), tokens[:, 2:4])
    torch.testing.assert_close(
        ple.lookup(tokens[:, 4:], tokens[:, 2:4]), out[:, 4:], rtol=0, atol=0
    )
    torch.testing.assert_close(ple.lookup(tokens[:, :0]), out[:, :0], rtol=0, atol=0)

"""Host checks for the two expert formats in Inkling 2 Mini."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tt_models.models.inkling2.checkpoint import Weights


@pytest.mark.parametrize("nvfp4", [True, False])
def test_expert(tmp_path: Path, nvfp4: bool) -> None:
    base = "model.llm.layers.6.mlp.experts."
    tensors = {}
    for suffix, rows in (("w13_weight", 64), ("w2_weight", 32)):
        name = base + suffix
        # Two experts. The first is all zero to expose a wrong byte offset.
        values = torch.zeros(2, rows, 32)
        values[1, ::2] = 1
        values[1, 1::2] = 2
        if nvfp4:
            # E2M1 nibbles (1, 2) or (2, 1) with an outer factor of 2.
            packed = torch.zeros(2, rows, 16, dtype=torch.uint8)
            packed[1, ::2] = 0x42
            packed[1, 1::2] = 0x24
            tensors[name] = packed
            tensors[name + "_scale"] = torch.ones(2, rows, 2).to(torch.float8_e4m3fn)
            tensors[name + "_amax"] = torch.tensor([0.0, 6.0])
            tensors[name + "_outer_scale_denominator"] = torch.tensor([3.0])
        else:
            tensors[name] = values.to(torch.float8_e4m3fn)
            tensors[name + "_scale"] = torch.full((2, rows, 1), 128, dtype=torch.uint8)
    shard = tmp_path / "experts.safetensors"
    save_file(tensors, shard)
    index = {"weight_map": dict.fromkeys(tensors, shard.name)}
    (tmp_path / "model.safetensors.index.json").write_bytes(json.dumps(index).encode())
    weights = Weights(tmp_path)
    gate, up, down = weights.expert(6, 1)
    assert gate.dtype == up.dtype == down.dtype == torch.bfloat16
    assert gate.shape == up.shape == down.shape == (32, 32)
    assert gate[0, :2].tolist() == ([2, 4] if nvfp4 else [2, 2])
    assert up[0, :2].tolist() == ([4, 2] if nvfp4 else [4, 4])
    assert torch.equal(down[::2], gate[::2])
    assert torch.equal(down[1::2], up[1::2])
    with pytest.raises(IndexError, match="No expert"):
        weights.expert(6, 2)
    with shard.open("r+b") as f:
        f.truncate(shard.stat().st_size - 1)
    with pytest.raises(EOFError, match="Truncated"):
        weights.expert(6, 1)

"""Exercise the optional host projection cache without model weights."""

from typing import Any, cast

import torch

from tt_models.models.qwen4.dense import configure_dense


def test_dense_fit_once_and_selection():
    torch.manual_seed(1)
    model = cast("Any", torch.nn.Module())
    model.linear_attn = torch.nn.Module()
    model.linear_attn.out_proj = torch.nn.Linear(32, 32, bias=False).bfloat16()
    model.linear_attn.in_proj_a = torch.nn.Linear(32, 32, bias=False).bfloat16()
    model.lm_head = torch.nn.Linear(32, 32, bias=False).bfloat16()
    attn = cast("Any", model.linear_attn)
    reference = attn.out_proj
    other = attn.in_proj_a
    head = model.lm_head
    assert configure_dense(model, cache_bytes=80000) == 1
    assert configure_dense(model) == 0
    assert model.lm_head is head
    assert attn.in_proj_a is other
    x = torch.randn(1, 2, 32, dtype=torch.bfloat16)
    expected = reference(x)
    actual = attn.out_proj(x)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0.04)
    packed = attn.out_proj.packed
    attn.out_proj(x)
    assert attn.out_proj.packed is packed


def test_dense_budget_retains_bf16():
    model = cast("Any", torch.nn.Module())
    model.shared_expert = torch.nn.Module()
    model.shared_expert.down_proj = torch.nn.Linear(8, 8, bias=False).bfloat16()
    original = model.shared_expert.down_proj
    assert configure_dense(model, cache_bytes=0) == 0
    assert model.shared_expert.down_proj is original

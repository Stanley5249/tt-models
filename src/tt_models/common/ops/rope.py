"""Rotary position embeddings for both models during prefill."""

import ttnn


def rotate_half(x: ttnn.Tensor) -> ttnn.Tensor:
    half = x.shape[-1] // 2
    shape = list(x.shape)
    x1 = ttnn.slice(x, [0, 0, 0, 0], shape[:-1] + [half])
    x2 = ttnn.slice(x, [0, 0, 0, half], shape)
    neg = ttnn.neg(x2)
    out = ttnn.concat([neg, x1], dim=-1)
    for t in (x1, x2, neg):
        t.deallocate(True)
    return out


def apply_rope(x: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
    rot = rotate_half(x)
    a = ttnn.mul(x, cos)
    b = ttnn.mul(rot, sin)
    rot.deallocate(True)
    out = ttnn.add(a, b)
    a.deallocate(True)
    b.deallocate(True)
    return out

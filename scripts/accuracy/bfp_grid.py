"""Check that a BFP-quantized checkpoint stays on its BFP grid in the device layouts.

    pixi run python scripts/accuracy/bfp_grid.py <snapshot dir> [--layers 0,15]

A checkpoint whose bf16 values already lie on the bfloat4_b or bfloat8_b grid,
such as Xylolabs' BFP4 GPTQ one, packs without rounding only if every block of
16 values that shares an exponent in the tilized device tensor is on the grid.
This applies the layouts that `FeedForward` and `Attention` upload (decode
streams and prefill copies) and rounds each block in torch, without ttnn: MLP
and experts against BFP4, attention against BFP8. It also checks that
`router.per_expert_scale` is 1, as when the scale is folded into the experts.
"""

import argparse
import json

import torch

from tt_models.models.gemma4.checkpoint import Checkpoint
from tt_models.models.gemma4.ops.feed_forward import down_blocks, gate_up_units

TP = 2
BFP4, BFP8 = 3, 7  # magnitude bits


def bfp_round(m: torch.Tensor, bits: int) -> torch.Tensor:
    """Round each row's blocks of 16 values to the BFP grid with `bits` magnitude bits."""
    blocks = m.float().reshape(*m.shape[:-1], -1, 16)
    expo = (blocks.abs().view(torch.int32) >> 23) & 0xFF
    shift = expo.amax(-1, keepdim=True) - 127 - (bits - 1)
    step = torch.ldexp(torch.ones_like(blocks), shift)
    q = torch.sign(blocks) * (blocks.abs() / step).round().clamp(max=2**bits - 1)
    return (q * step).reshape(m.shape)


def layer_tensors(ckpt: Checkpoint, i: int):
    """(name, device-layout tensor, bits) of decoder layer `i`."""
    p = f"layers.{i}."
    yield "exp_gu", gate_up_units(ckpt.get(p + "experts.gate_up_proj"), TP), BFP4
    yield "exp_d", down_blocks(ckpt.get(p + "experts.down_proj"), TP, 24), BFP4
    g, u, d = (ckpt.get(p + f"mlp.{n}_proj.weight") for n in ("gate", "up", "down"))
    yield "mlp_gu", gate_up_units(torch.cat([g[None], u[None]], 1), TP), BFP4
    yield "mlp_d", down_blocks(d[None], TP, 24), BFP4
    n = g.shape[0] // TP
    halves = [w.T[:, c * n : (c + 1) * n] for c in range(TP) for w in (g, u)]
    yield "mlp_gate_up", torch.cat(halves, -1), BFP4
    yield "mlp_down", d.T, BFP4
    for a in "qkvo":
        key = p + f"self_attn.{a}_proj.weight"
        if "model.language_model." + key in ckpt.weight_map:
            yield f"{a}_proj", ckpt.get(key).T, BFP8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--layers", default=None, help="comma-separated; default all")
    args = ap.parse_args()
    ckpt = Checkpoint(args.model)
    layers = (
        [int(x) for x in args.layers.split(",")]
        if args.layers
        else range(ckpt.config.num_hidden_layers)
    )
    checked, off = 0, []
    for i in layers:
        for name, t, bits in layer_tensors(ckpt, i):
            checked += 1
            t = t.float()
            if not torch.equal(bfp_round(t, bits), t):
                off.append(f"L{i}.{name}")
                print(f"off grid: L{i}.{name}", flush=True)
        scale = ckpt.get(f"layers.{i}.router.per_expert_scale")
        if not torch.all(scale == 1):
            print(f"L{i}: per_expert_scale is not 1", flush=True)
        print(f"layer {i} checked", flush=True)
    print(json.dumps({"checked": checked, "off_grid": off}), flush=True)


if __name__ == "__main__":
    main()

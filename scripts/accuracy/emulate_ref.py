"""Reference logits of the HF model with the device's weight rounding, for compare.py.

Runs the four README segments of compare.py's protocol through the HF layers
with every weight rounded as the device stores it (BFP8 attention, MLP and LM
head, BFP4 experts; torch rounding, no ttnn), in float32 or bfloat16, and saves
the logits from position `prompt - 1` where compare.py looks for its reference
with `--ref-suffix`. Comparing the device against this reference leaves out the
weight rounding, so the KL measures the device's computation alone.

    pixi run python scripts/accuracy/emulate_ref.py {device,exact,exact_dense,exact_experts} {fp32,bf16} [model]

With `model`, a checkpoint such as the mixed one with Xylolabs' experts, the
layer weights come from it and the suffix gets its folder name.
"""

import os
import sys
import time

import torch
from compare import ROOT, segments
from transformers.models.gemma4 import modeling_gemma4 as hf

from tt_models.models.gemma4.checkpoint import Checkpoint
from tt_models.models.gemma4.reference import Reference, attention_masks

OFFSETS = [0, 1024, 2048, 3072]
PROMPT, STEPS = 128, 128
DENSE = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
]


def bfp(w: torch.Tensor, mbits: int, dim: int) -> torch.Tensor:
    """Round w to BFP with blocks of 16 along `dim`: shared max exponent, mbits
    magnitude bits including the explicit leading one, round to nearest even."""
    x = w.float().movedim(dim, -1)
    b = x.reshape(*x.shape[:-1], -1, 16)
    e = torch.floor(torch.log2(b.abs().amax(-1, keepdim=True).clamp(min=1e-38)))
    st = torch.exp2(e - (mbits - 1))
    q = (b / st).round().clamp(-(2**mbits - 1), 2**mbits - 1) * st
    return q.reshape(x.shape).movedim(-1, dim)


def device_weights(state: dict, dense: bool = True, experts: bool = True) -> dict:
    """The layer's weights as the device stores them. Torch weights are [out, in]
    and the device blocks run along the outputs. `dense` or `experts` False
    keeps that part exact, as Q4_0 kernels would."""
    out = dict(state)
    for k in [k for k in DENSE if k in state and dense]:
        out[k] = bfp(state[k], 7, 0)
    for k in ("experts.gate_up_proj", "experts.down_proj")[: 2 * experts]:
        w = state[k]
        out[k] = torch.cat([bfp(w[i : i + 8], 3, 1) for i in range(0, w.shape[0], 8)])
    return out


def main():
    variant, dtype_name = sys.argv[1], sys.argv[2]
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    suffix = f"-{variant}-{dtype_name}"
    # EXACT_LAYERS=0-4 keeps only those layers' experts exact for exact_experts.
    lo, hi = map(int, os.environ.get("EXACT_LAYERS", "0-29").split("-"))
    exact_layers = range(lo, hi + 1)
    if "EXACT_LAYERS" in os.environ:
        suffix += f"-L{lo}-{hi}"
    weights = Checkpoint(sys.argv[3]) if len(sys.argv) > 3 else None
    if weights is not None:
        suffix += f"-{weights.root.name}"
    torch.set_num_threads(16)
    ckpt = Checkpoint()
    ref = Reference(ckpt, dtype=dtype)
    cfg = ref.config
    total = PROMPT + STEPS
    pos = torch.arange(total)
    masks = {
        k: v.to(dtype) for k, v in attention_masks(total, cfg.sliding_window).items()
    }
    xs = [ref.embed(ids) for ids in segments(ckpt, OFFSETS, total)]
    t0 = time.time()
    for i in range(cfg.num_hidden_layers):
        state = (weights or ckpt).layer(i)
        if variant == "exact_experts" and i not in exact_layers:
            state = device_weights(state)
        elif variant != "exact":
            state = device_weights(
                state, variant != "exact_dense", variant != "exact_experts"
            )
        with torch.device("meta"):
            layer = hf.Gemma4TextDecoderLayer(cfg, i)
        layer.load_state_dict(
            {k: v.to(dtype) for k, v in state.items()}, strict=True, assign=True
        )
        layer.eval()
        xs = [ref.layer_forward(layer, x, pos, masks) for x in xs]
        del layer, state
        print(f"layer {i} {time.time() - t0:.0f}s", flush=True)
    norm = hf.Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight.data = ckpt.get("norm.weight").to(dtype)
    head = ckpt.get("embed_tokens.weight")
    if variant != "exact":
        head = bfp(head, 7, 0)
    head = head.to(dtype)
    cap = cfg.final_logit_softcapping
    assert cap is not None
    for o, x in zip(OFFSETS, xs, strict=True):
        with torch.no_grad():
            lg = (norm(x[0, PROMPT - 1 :]) @ head.T).float()
            lg = torch.tanh(lg / cap) * cap
        tag = f"-at{o}" if o else ""
        path = ROOT / "cache" / "ref" / f"readme-bos{tag}-n{total}-from{PROMPT - 1}-L30"
        torch.save(lg, f"{path}{suffix}.pt")
    print("saved", suffix, flush=True)


if __name__ == "__main__":
    main()

"""Weights-only KL in compare.py's protocol, on the CPU.

fp32 HF forward of compare.py's four README segments (128-token prompt, 128
teacher-forced steps, positions 127..255) with weights rounded as the device
stores them, scored against the cached fp32 reference logits. Torch-only BFP
rounding (no ttnn host conversion, so it can run next to a device job).

    pixi run python scripts/accuracy/emulate_weights.py <out.json> [variants] [xylo]

`variants` is a comma list of device, q4clamp, q4exact, xylo and exact; `xylo`
is a checkpoint folder whose experts replace Google's in the xylo variant.
"""

import json
import sys
import time
from pathlib import Path

import torch
from compare import ROOT, metrics, prompt_tokens
from transformers.models.gemma4 import modeling_gemma4 as hf

from tt_models.models.gemma4.checkpoint import Checkpoint
from tt_models.models.gemma4.reference import Reference, attention_masks

torch.set_num_threads(16)
OFFSETS = [0, 1024, 2048, 3072]
PROMPT, STEPS = 128, 128


def bfp(w: torch.Tensor, mbits: int, dim: int) -> torch.Tensor:
    """Round w to BFP with blocks of 16 along `dim`: shared max exponent, mbits
    magnitude bits including the explicit leading one, round to nearest even."""
    x = w.float().movedim(dim, -1)
    b = x.reshape(*x.shape[:-1], -1, 16)
    e = torch.floor(torch.log2(b.abs().amax(-1, keepdim=True).clamp(min=1e-38)))
    st = torch.exp2(e - (mbits - 1))
    q = (b / st).round().clamp(-(2**mbits - 1), 2**mbits - 1) * st
    return q.reshape(x.shape).movedim(-1, dim)


def q4(w: torch.Tensor, dim: int, clamp: bool) -> torch.Tensor:
    """The checkpoint's Q4_0 grid along 32-blocks of `dim` (the input), with -8
    clamped to -7 if `clamp`. Exact weights are q4(clamp=False) == w."""
    x = w.float().movedim(dim, -1)
    b = x.reshape(*x.shape[:-1], -1, 32)
    nz = torch.where(b != 0, b.abs(), torch.full_like(b, float("inf")))
    s0 = nz.amin(-1, keepdim=True)
    s0 = torch.where(torch.isinf(s0), torch.ones_like(s0), s0)
    s = s0.clone()
    done = torch.zeros_like(s0, dtype=torch.bool)
    for k in range(1, 9):
        r = b / (s0 / k)
        ok = ((r - r.round()).abs().amax(-1, keepdim=True) < 0.05) & (
            r.round().abs().amax(-1, keepdim=True) <= 8
        )
        s = torch.where(ok & ~done, s0 / k, s)
        done |= ok
    q = (b / s).round()
    if clamp:
        q = q.clamp(-7, 7)
    return (q * s).reshape(x.shape).movedim(-1, dim)


DENSE = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
]


def chunked(f, w: torch.Tensor, *args) -> torch.Tensor:
    """f over slices of 8 experts, to bound host memory."""
    return torch.cat([f(w[i : i + 8], *args) for i in range(0, w.shape[0], 8)])


def variant(name: str, state: dict, xylo: dict) -> dict:
    out = dict(state)
    if name == "exact":
        return out
    for k in [k for k in DENSE if k in state]:  # [out, in]: blocks along out
        out[k] = bfp(state[k], 7, 0)
    gu, down = state["experts.gate_up_proj"], state["experts.down_proj"]
    if name == "device":
        out["experts.gate_up_proj"] = chunked(bfp, gu, 3, 1)  # [E, 2I, H]: along 2I
        out["experts.down_proj"] = chunked(bfp, down, 3, 1)  # [E, H, I]: along H
    elif name == "q4clamp":
        out["experts.gate_up_proj"] = chunked(q4, gu, 2, True)
        out["experts.down_proj"] = chunked(q4, down, 2, True)
    elif name == "q4exact":
        pass
    elif name == "xylo":
        out["experts.gate_up_proj"] = xylo["experts.gate_up_proj"]
        out["experts.down_proj"] = xylo["experts.down_proj"]
        out["router.per_expert_scale"] = xylo["router.per_expert_scale"]
    else:
        raise ValueError(name)
    return out


def main():
    out_path = sys.argv[1]
    names = (
        sys.argv[2].split(",")
        if len(sys.argv) > 2
        else [
            "device",
            "q4clamp",
            "q4exact",
            "xylo",
            "exact",
        ]
    )
    ckpt, xck = Checkpoint(), Checkpoint(sys.argv[3]) if "xylo" in names else None
    ref = Reference(ckpt)
    cfg = ref.config
    total = PROMPT + STEPS
    text = prompt_tokens(ckpt, max(OFFSETS) + total + 1)
    segs = [text[o : o + total] for o in OFFSETS]
    refs = [
        torch.load(
            ROOT
            / "cache"
            / "ref"
            / f"readme{f'-at{o}' if o else ''}-n{total}-from{PROMPT - 1}-L30.pt"
        )
        for o in OFFSETS
    ]
    pos = torch.arange(total)
    masks = attention_masks(total, cfg.sliding_window)
    xs = {n: [ref.embed(s) for s in segs] for n in names}
    t0 = time.time()
    for i in range(cfg.num_hidden_layers):
        state = ckpt.layer(i)
        xylo = (
            {
                k: xck.get(f"layers.{i}.{k}")
                for k in (
                    "experts.gate_up_proj",
                    "experts.down_proj",
                    "router.per_expert_scale",
                )
            }
            if xck
            else {}
        )
        for n in names:
            with torch.device("meta"):
                layer = hf.Gemma4TextDecoderLayer(cfg, i)
            st = {k: v.float() for k, v in variant(n, state, xylo).items()}
            layer.load_state_dict(st, strict=True, assign=True)
            layer.eval()
            xs[n] = [ref.layer_forward(layer, x, pos, masks) for x in xs[n]]
            del layer, st
        print(f"layer {i} {time.time() - t0:.0f}s", flush=True)
    emb = ckpt.get("embed_tokens.weight")
    norm = hf.Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight.data = ckpt.get("norm.weight").float()
    cap = cfg.final_logit_softcapping
    assert cap is not None
    results = {}
    for n in names:
        head = emb.float() if n == "exact" else bfp(emb, 7, 0)
        rows = []
        for o, x, r in zip(OFFSETS, xs[n], refs):
            with torch.no_grad():
                lg = norm(x[0, PROMPT - 1 :]) @ head.T
                lg = torch.tanh(lg / cap) * cap
            rows += [
                {"offset": o, "pos": PROMPT - 1 + j, **metrics(lg[j], r[j])}
                for j in range(lg.shape[0])
            ]
        kl = sum(x["kl"] for x in rows) / len(rows)
        t1 = sum(x["top1"] for x in rows) / len(rows)
        results[n] = {"kl": kl, "top1": t1, "rows": rows}
        print(f"{n}: KL {kl:.4f} top1 {t1:.3f} n={len(rows)}", flush=True)
    Path(out_path).write_text(json.dumps(results), newline="\n")


if __name__ == "__main__":
    main()

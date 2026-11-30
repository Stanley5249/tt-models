"""How many columns survive a provable BFP4-coarse bound around the BFP8 head logits?

pixi run python scripts/accuracy/head_bound.py <head_inputs.pt> [positions]
"""

import sys

import torch

from tt_models.models.gemma4.checkpoint import Checkpoint

torch.set_num_threads(20)
d = torch.load(sys.argv[1])
h = d["h"].float()
n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
idx = torch.linspace(0, h.shape[0] - 1, n).long()
h = h[idx]
W = Checkpoint().get("embed_tokens.weight")  # [V, K] bf16
V, K = W.shape


def bfp(w, mbits):  # w [V, K]: blocks of 16 along V for every k
    v = w.shape[0]
    b = w.float().T.contiguous().reshape(K, v // 16, 16)
    e = torch.floor(torch.log2(b.abs().amax(-1, keepdim=True).clamp(min=1e-38)))
    st = torch.exp2(e - (mbits - 1))
    q = (b / st).round().clamp(-(2**mbits - 1), 2**mbits - 1) * st
    return q.reshape(K, v).T.contiguous(), st.reshape(K, v // 16)


chunks = []
for lo in range(0, V, 16384):
    w = W[lo : lo + 16384]
    w8, _ = bfp(w, 7)
    w4, st4 = bfp(w, 3)
    l8 = h @ w8.T
    l4 = h @ w4.T
    dw = w8 - w4
    cs = dw.norm(dim=1)  # [v]
    stv = st4.repeat_interleave(
        16, dim=1
    ).T  # [v, K] max |w8-w4| <= st (clamp) -> use exact max per group
    amax = (dw.abs().reshape(-1, 16, K).amax(1)).repeat_interleave(
        16, 0
    )  # [v, K] group max of |dw|
    hol = h.abs() @ amax.T  # sum_k |h_k| max_group |dw|
    chunks.append((l8, l4, cs, hol))
    print(lo, flush=True)
l8 = torch.cat([c[0] for c in chunks], 1)
l4 = torch.cat([c[1] for c in chunks], 1)
cs = torch.cat([c[2] for c in chunks])
hol = torch.cat([c[3] for c in chunks], 1)
if d["raw"]:
    raw = d["raw"][0][:8, :16384]
    print(
        "emulation vs device max |diff|:",
        (raw - (d["h"][:8].float() @ bfp(W[:16384], 7)[0].T)).abs().max().item(),
    )
hn = h.norm(dim=1, keepdim=True)
err = (l8 - l4).abs()
print("hnorm mean", hn.mean().item(), "top logit mean", l8.max(1).values.mean().item())
print("actual |l8-l4| max/mean", err.max().item(), err.mean().item())
for name, E in [("cauchy", hn * cs[None]), ("holder", hol)]:
    E = E * 1.001 + 1e-3
    lo = (l4 - E).max(1, keepdim=True).values
    surv = ((l4 + E) >= lo).sum(1).float()
    print(
        name,
        "E mean",
        E.mean().item(),
        "survivors median/mean/max",
        surv.median().item(),
        surv.mean().item(),
        surv.max().item(),
    )
# actual-error oracle: how many if the bound were k * actual max error
for k in (1, 2, 4):
    E = k * err.max(1, keepdim=True).values
    lo = (l4 - E).max(1, keepdim=True).values
    surv = ((l4 + E) >= lo).sum(1).float()
    print(
        "uniform",
        k,
        "x max err: survivors",
        surv.median().item(),
        surv.mean().item(),
        surv.max().item(),
    )

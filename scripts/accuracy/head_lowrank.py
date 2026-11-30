"""Low-rank coarse head with a residual Cauchy-Schwarz bound: columns kept at ranks 128-1024.

pixi run python scripts/accuracy/head_lowrank.py <head_inputs.pt>
"""

import sys

import torch

from tt_models.models.gemma4.checkpoint import Checkpoint

torch.set_num_threads(20)
h = torch.load(sys.argv[1])["h"].float()
h = h[torch.linspace(0, h.shape[0] - 1, 384).long()]
W = Checkpoint().get("embed_tokens.weight")
G = torch.zeros(2816, 2816, dtype=torch.float64)
for lo in range(0, W.shape[0], 32768):
    w = W[lo : lo + 32768].float()
    G += (w.T @ w).double()
ev, U = torch.linalg.eigh(G)
U = U.flip(1).float()
ev = ev.flip(0)
Hh = h @ U
for r in (128, 256, 512, 1024):
    hp = Hh[:, r:].norm(dim=1, keepdim=True)
    surv = []
    for lo in range(0, W.shape[0], 32768):
        w = W[lo : lo + 32768].float() @ U
        c = Hh[:, :r] @ w[:, :r].T
        E = hp * w[:, r:].norm(dim=1)[None] * 1.001 + 1e-2
        surv.append((c, E))
    c = torch.cat([s[0] for s in surv], 1)
    E = torch.cat([s[1] for s in surv], 1)
    lo_ = (c - E).max(1, keepdim=True).values
    n = ((c + E) >= lo_).sum(1).float()
    print(
        r,
        "W energy",
        (ev[:r].sum() / ev.sum()).item(),
        "h energy",
        (Hh[:, :r].norm(dim=1) ** 2 / h.norm(dim=1) ** 2).mean().item(),
        "survivors median/mean/max",
        n.median().item(),
        n.mean().item(),
        n.max().item(),
        flush=True,
    )

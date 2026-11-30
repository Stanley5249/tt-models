"""Capture the LM head inputs h (bf16) of real prefill positions and a few raw logit rows.

pixi run python scripts/accuracy/head_inputs.py <out.pt>
"""

import json
import sys
from pathlib import Path

import torch
import ttnn

from tt_models.common.mesh import open_n300
from tt_models.models.gemma4.model import Gemma4TT

ROOT = Path.home() / "repo/tt-models"
out = Path(sys.argv[1])
sets = json.loads((ROOT / "scripts/accuracy/eval_windows.json").read_text())
rows = [torch.tensor(r) for s in sets.values() for r in s]
torch.manual_seed(0)
rows += [torch.randint(1000, 200000, (257,)) for _ in range(2)]
hs, raws = [], []

with open_n300(trace_region_size=0) as mesh:
    model = Gemma4TT(mesh, max_batch=1)
    tables = model.allocate_kv_cache(1, 512)
    head = model.lm_head

    class Spy:
        def __getattr__(self, name):
            return getattr(head, name)

        def __call__(self, h, weight, logits=None):
            t = ttnn.to_torch(h, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
            hs.append(t[0, 0].to(torch.bfloat16).clone())
            r = head(h, weight, logits)
            if logits is not None and len(raws) < 2:
                lg = ttnn.to_torch(
                    logits.cpu(), mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=-1)
                )
                raws.append(lg.float().reshape(-1, model.vocab)[:8].clone())
            return r

    model.lm_head = Spy()  # pyrefly: ignore [bad-assignment] - a recording wrapper
    for i, r in enumerate(rows):
        model.prefill(r[:256], 0, tables[:, 0], all_logits=True)
        print(i, flush=True)
h = torch.cat([t.reshape(-1, model.hidden) for t in hs])
torch.save({"h": h, "raw": raws}, out)
print(h.shape)

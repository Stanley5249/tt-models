"""Time pair_reduce on prefill-sized tensors and compare it bit for bit with saved outputs.

    [ADDERS=n] [MAX_PAGES=n] pixi run python scripts/bench/pair_reduce.py [rows...]

The first run of a row count saves its output to artifacts/pair_ref_<rows>.pt;
later runs print whether they match it. Also prints the difference from the
host bf16 sum, which differs by rounding.
"""

import os
import statistics
import sys
import time
from pathlib import Path

import torch
import ttnn

from tt_models.common.mesh import open_n300
from tt_models.models.gemma4.ops import pair_reduce as pr
from tt_models.models.gemma4.ops.placement import Placement

pr.ADDERS = int(os.environ.get("ADDERS", pr.ADDERS))  # pyrefly: ignore [bad-assignment]
pr.MAX_PAGES = int(os.environ.get("MAX_PAGES", pr.MAX_PAGES))  # pyrefly: ignore [bad-assignment]
rows_list = [int(a) for a in sys.argv[1:]] or [64, 256, 1024]
with open_n300() as mesh:
    place = Placement(mesh)
    place.split_grid(False)
    for rows in rows_list:
        torch.manual_seed(0)
        parts = torch.randn(2, 1, rows, 2816).to(torch.bfloat16)
        x = ttnn.from_torch(
            parts,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        times = []
        for rep in range(12):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            out = pr.pair_reduce(place, x, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.synchronize_device(mesh)
            times.append((time.perf_counter() - t0) * 1e3)
            if rep < 11:
                out.deallocate(True)
        got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
        want = (parts[0].float() + parts[1].float()).to(torch.bfloat16)
        exact = all(torch.equal(got[c], want) for c in range(2))
        diff = (got.float() - want.float()).abs().max().item()
        ref = Path(f"artifacts/pair_ref_{rows}.pt")
        same = torch.equal(got, torch.load(ref)) if ref.exists() else None
        if same is None:
            torch.save(got, ref)
        mb = rows * 2816 * 2 / 1e6
        t = statistics.median(times[2:])
        print(
            f"rows={rows}: {t:.3f} ms, {mb / t:.2f} GB/s per direction, exact={exact} maxdiff={diff:.4g} same_as_ref={same}",
            flush=True,
        )
        out.deallocate(True)
        x.deallocate(True)

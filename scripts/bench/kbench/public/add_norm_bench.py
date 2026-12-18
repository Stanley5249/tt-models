"""Time ttnn.add followed by rms_norm, and add_norm, at [1, 1, 32, 2880], as the grader does.

./tt python scripts/bench/add_norm_bench.py
"""

import torch
import ttnn
from optime import TRACE_REGION, time_op

from tt_models.common.mesh import open_n300
from tt_models.common.ops.norm import gamma_tile_row, rms_norm

with open_n300(TRACE_REGION) as mesh:

    def put(t):
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    x, y = (put(torch.randn(1, 1, 32, 2880).bfloat16()) for _ in range(2))
    gam = put(gamma_tile_row(torch.ones(2880)))

    def two():
        s = ttnn.add(x, y, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return s, rms_norm(s, gam, 1e-6, ttnn.DRAM_MEMORY_CONFIG)

    print(f"ttnn.add + rms_norm: {time_op(mesh, two).text()}", flush=True)
    try:
        from tt_models.common.ops.add_norm import add_norm

        t = time_op(mesh, lambda: add_norm(x, y, gam, 1e-6, ttnn.DRAM_MEMORY_CONFIG))
        print(f"add_norm: {t.text()}", flush=True)
    except NotImplementedError:
        print("add_norm: not implemented", flush=True)

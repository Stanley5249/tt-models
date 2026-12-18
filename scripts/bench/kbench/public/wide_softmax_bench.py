"""Time wide_softmax at width 65536 as the grader does, next to ttnn.softmax for comparison.

./tt python scripts/bench/wide_softmax_bench.py
"""

import torch
import ttnn
from optime import TRACE_REGION, time_op

from tt_models.common.mesh import open_n300

WIDTH = 65536

with open_n300(TRACE_REGION) as mesh:
    x = ttnn.from_torch(
        (torch.randn(1, 1, 32, WIDTH) * 10).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    t = time_op(mesh, lambda: ttnn.softmax(ttnn.multiply(x, 0.7), -1), per_trace=4)
    print(f"ttnn.multiply + ttnn.softmax: {t.text()}", flush=True)
    try:
        from tt_models.common.ops.wide_softmax import wide_softmax

        t = time_op(mesh, lambda: wide_softmax(x, 0.7), per_trace=4)
        print(f"wide_softmax: {t.text()}", flush=True)
    except NotImplementedError:
        print("wide_softmax: not implemented", flush=True)

"""Time pair_reduce of a [1, 1, 1024, 2048] partial, BF16 and BFP8, as the grader does.

./tt python scripts/bench/pair_reduce_bfp8_bench.py
"""

import torch
import ttnn
from optime import TRACE_REGION, time_op

from tt_models.common.mesh import open_n300
from tt_models.common.ops.pair_reduce import pair_reduce
from tt_models.common.ops.placement import Placement

ROWS, COLS = 1024, 2048

with open_n300(TRACE_REGION) as mesh:
    place = Placement(mesh)
    for dtype in (ttnn.bfloat16, ttnn.bfloat8_b):
        parts = torch.randn(2, 1, ROWS, COLS).bfloat16()
        x = ttnn.from_torch(
            parts,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x = ttnn.reshape(x, [1, 1, ROWS, COLS])
        try:
            print(
                f"{dtype}: {time_op(mesh, lambda: pair_reduce(place, x), per_trace=4).text()}",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            print(f"{dtype}: failed: {e}", flush=True)

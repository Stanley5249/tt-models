"""Time one 512-row prefill pass of Inkling's convolve at 2304 and 1024 channels, as the grader does.

./tt python scripts/bench/convolve_prefill_bench.py
"""

import torch
import ttnn
from optime import TRACE_REGION, time_op

from tt_models.common.mesh import open_n300
from tt_models.models.inkling2.ops.convolve import TAPS, convolve, state_shape
from tt_models.models.inkling2.ops.parts import Span, parts_page, prefill_parts


def put(mesh, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=layout,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


with open_n300(TRACE_REGION) as mesh:
    for channels in (2304, 1024):
        state = put(mesh, torch.zeros(state_shape(4, 8, channels)))
        factors = put(mesh, torch.randn(1, TAPS, 1, channels))
        x = put(mesh, torch.randn(1, 1, 512, channels))
        page = put(
            mesh,
            parts_page(prefill_parts(Span(1, 512, 512, 0))),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
        )
        t = time_op(mesh, lambda: convolve(x, state, factors, page, 4), per_trace=4)
        print(f"{channels} channels: {t.text()}", flush=True)

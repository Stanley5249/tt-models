"""Hidden checks of chip_sum: shapes whose pages per adder are odd or not a multiple of a packet; no slowdown."""

import torch
import ttnn
from _common import TRACE_REGION, Result, main, time_op

CASES = [
    (32, 2048),
    (32, 2304),
    (64, 512),
    (32, 768),
    (96, 256),
    (1024, 2048),
    (32, 8192),
]


def body(res: Result) -> None:
    from tt_models.common.ops.chip_sum import chip_sum

    from tt_models.common.mesh import open_n300
    from tt_models.common.ops.placement import Placement

    with open_n300(TRACE_REGION) as mesh:
        place = Placement(mesh)

        def partials(rows: int, cols: int) -> tuple[torch.Tensor, ttnn.Tensor]:
            g = torch.Generator().manual_seed(rows * 7 + cols)
            parts = torch.randn(2, rows, cols, generator=g).bfloat16()
            x = ttnn.from_torch(
                parts.reshape(2, 1, rows, cols),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            return parts, ttnn.reshape(x, [1, 1, rows, cols])

        for rows, cols in CASES:

            def case(rows=rows, cols=cols):
                parts, x = partials(rows, cols)
                out = chip_sum(place, x)
                got = [
                    ttnn.to_torch(t).float().reshape(rows, cols)
                    for t in ttnn.get_device_tensors(out)
                ]
                want = parts[0].float() + parts[1].float()
                if not torch.equal(got[0], got[1]):
                    return False, "chips differ"
                err = (got[0] - want).abs()
                return bool(
                    torch.all(err <= want.abs() * 2**-7 + 1e-6)
                ), f"max error {float(err.max()):.3g}"

            res.attempt(f"{rows}x{cols}", case)
        if res.correct:
            _, x = partials(1024, 2048)
            res.perf["1024x2048_us"] = time_op(
                mesh, lambda: chip_sum(place, x), per_trace=4
            ).us


main(body)

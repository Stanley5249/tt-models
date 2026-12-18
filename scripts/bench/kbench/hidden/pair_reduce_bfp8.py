"""Hidden checks of pair_reduce with BF16 and BFP8 partials; time both at [1, 1, 1024, 2048]."""

import torch
import ttnn
from _common import TRACE_REGION, Result, main, no_slower, time_op

CASES = [(32, 2048), (32, 2304), (64, 512), (1024, 2048), (512, 2880), (2048, 1024)]


def body(res: Result) -> None:
    from tt_models.common.mesh import open_n300
    from tt_models.common.ops.pair_reduce import pair_reduce
    from tt_models.common.ops.placement import Placement

    with open_n300(TRACE_REGION) as mesh:
        place = Placement(mesh)

        def partials(
            rows: int, cols: int, dtype: ttnn.DataType, seed: int
        ) -> tuple[torch.Tensor, ttnn.Tensor]:
            g = torch.Generator().manual_seed(seed)
            parts = (
                torch.randn(2, rows, cols, generator=g)
                * torch.rand(1, 1, cols, generator=g)
                * 4
            ).bfloat16()
            x = ttnn.from_torch(
                parts.reshape(2, 1, rows, cols),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            x = ttnn.reshape(x, [1, 1, rows, cols])
            held = torch.stack(
                [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(x)]
            ).reshape(2, rows, cols)
            return held, x

        for dtype, name in ((ttnn.bfloat16, "bf16"), (ttnn.bfloat8_b, "bfp8")):
            for rows, cols in CASES:

                def case(rows=rows, cols=cols, dtype=dtype):
                    held, x = partials(rows, cols, dtype, rows + cols)
                    out = pair_reduce(place, x)
                    got = [
                        ttnn.to_torch(t).float().reshape(rows, cols)
                        for t in ttnn.get_device_tensors(out)
                    ]
                    if out.dtype != ttnn.bfloat16:
                        return False, f"output {out.dtype}"
                    if not torch.equal(got[0], got[1]):
                        return False, "chips differ"
                    want = held[0] + held[1]
                    err = (got[0] - want).abs()
                    return bool(
                        torch.all(err <= want.abs() * 2**-7 + 1e-6)
                    ), f"max error {float(err.max()):.3g}"

                res.attempt(f"{name}_{rows}x{cols}", case)
        if res.correct:
            for dtype, name in ((ttnn.bfloat16, "bf16"), (ttnn.bfloat8_b, "bfp8")):
                _, x = partials(1024, 2048, dtype, 5)
                res.perf[f"{name}_1024x2048_us"] = time_op(
                    mesh, lambda: pair_reduce(place, x), per_trace=4
                ).us
            no_slower(res, "pair_reduce_bfp8")


main(body)

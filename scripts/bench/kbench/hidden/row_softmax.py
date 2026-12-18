"""Hidden checks of row_softmax: widths up to 8192, fewer rows, other scales and large values."""

import torch
import ttnn
from _common import (
    TRACE_REGION,
    Result,
    chips,
    count_ops,
    main,
    one_program,
    put,
    time_op,
)

CASES = [
    (32, 1024, 0.5),
    (8, 2048, 1.0),
    (1, 4096, 0.125),
    (17, 8192, 0.5),
    (32, 2880, 2.0),
    (4, 32, 1.0),
]


def body(res: Result) -> None:
    from tt_models.common.ops.row_softmax import row_softmax

    from tt_models.common.mesh import open_n300

    with open_n300(TRACE_REGION) as mesh:
        for rows, width, scale in CASES:

            def case(rows=rows, width=width, scale=scale):
                g = torch.Generator().manual_seed(7 * width + rows)
                spread = torch.linspace(0.5, 60, rows).reshape(1, 1, rows, 1)
                x = (
                    torch.randn(1, 1, rows, width, generator=g) * spread + 30
                ).bfloat16()
                x[..., 0, width // 3] = 300  # one very large value
                tx = put(mesh, x)
                out, called = count_ops(
                    lambda: row_softmax(tx, scale, ttnn.DRAM_MEMORY_CONFIG)
                )
                ok, detail = one_program(called)
                if not ok:
                    return False, detail
                got = chips(out)
                want = torch.softmax(x.float() * scale, -1)
                for c in got:
                    if list(c.shape) != [1, 1, rows, width]:
                        return False, f"shape {list(c.shape)}"
                    err = (c - want).abs()
                    if not torch.all(
                        err <= 0.05 * want + 1e-3 * want.amax(-1, keepdim=True)
                    ):
                        return False, f"max error {float(err.max()):.3g}"
                    if not torch.all(err.sum(-1) <= 0.04):
                        return False, f"row L1 error {float(err.sum(-1).max()):.3g}"
                return True, ""

            res.attempt(f"rows{rows}_w{width}_s{scale}", case)
        if res.correct:
            x = put(mesh, torch.randn(1, 1, 32, 4096).bfloat16())
            res.perf["w4096_us"] = time_op(
                mesh, lambda: row_softmax(x, 0.5, ttnn.DRAM_MEMORY_CONFIG)
            ).us


main(body)

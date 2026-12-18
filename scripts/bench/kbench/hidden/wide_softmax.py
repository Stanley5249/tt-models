"""Hidden checks of wide_softmax: widths 8192 to 131072, large values; time at width 65536."""

import torch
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

CASES = [(8192, 1.0), (9216, 0.5), (65536, 0.7), (131072, 1.0), (40960, 2.0)]


def inputs(width: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    spread = torch.linspace(0.5, 40, 32).reshape(1, 1, 32, 1)
    x = torch.randn(1, 1, 32, width, generator=g) * spread + 25
    x[0, 0, 3, width - 5] = 400  # a peak near the end
    x[0, 0, 9, :] = -50  # a flat row
    return x.bfloat16()


def body(res: Result) -> None:
    from tt_models.common.ops.wide_softmax import wide_softmax

    from tt_models.common.mesh import open_n300

    with open_n300(TRACE_REGION) as mesh:
        for width, scale in CASES:

            def case(width=width, scale=scale):
                x = inputs(width, width + 1)
                tx = put(mesh, x)
                out, called = count_ops(lambda: wide_softmax(tx, scale))
                ok, detail = one_program(called)
                if not ok:
                    return False, detail
                want = torch.softmax(x.float() * scale, -1)
                for c in chips(out):
                    if list(c.shape) != [1, 1, 32, width]:
                        return False, f"shape {list(c.shape)}"
                    err = (c - want).abs()
                    if not torch.all(
                        err <= 0.05 * want + 1e-3 * want.amax(-1, keepdim=True)
                    ):
                        return False, f"max error {float(err.max()):.3g}"
                    if not torch.all(err.sum(-1) <= 0.04):
                        return False, f"row L1 error {float(err.sum(-1).max()):.3g}"
                return True, ""

            res.attempt(f"w{width}_s{scale}", case)
        if res.correct:
            x = put(mesh, inputs(65536, 3))
            res.perf["w65536_us"] = time_op(
                mesh, lambda: wide_softmax(x, 0.7), per_trace=4
            ).us


main(body)

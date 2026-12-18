"""Hidden checks of add_norm: widths, row counts and value ranges; time at [1, 1, 32, 2880]."""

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

CASES = [(32, 2048), (8, 2880), (1, 1536), (32, 4096), (16, 2304), (32, 1024)]


def body(res: Result) -> None:
    from tt_models.common.ops.add_norm import add_norm

    from tt_models.common.mesh import open_n300
    from tt_models.common.ops.norm import gamma_tile_row

    with open_n300(TRACE_REGION) as mesh:
        for rows, width in CASES:

            def case(rows=rows, width=width):
                g = torch.Generator().manual_seed(width * 3 + rows)
                scale = torch.logspace(-2, 1.5, 32)[:rows].reshape(1, 1, rows, 1)
                x = (torch.randn(1, 1, rows, width, generator=g) * scale).bfloat16()
                y = (torch.randn(1, 1, rows, width, generator=g) * scale).bfloat16()
                w = 1 + 0.3 * torch.randn(width, generator=g)
                eps = 1e-6
                tx, ty, tg = put(mesh, x), put(mesh, y), put(mesh, gamma_tile_row(w))
                (s, h), called = count_ops(
                    lambda: add_norm(tx, ty, tg, eps, ttnn.DRAM_MEMORY_CONFIG)
                )
                ok, detail = one_program(called)
                if not ok:
                    return False, detail
                want_s = (x.float() + y.float()).bfloat16().float()
                want_h = (
                    want_s
                    * torch.rsqrt(want_s.square().mean(-1, keepdim=True) + eps)
                    * w.bfloat16().float()
                )
                for gs, gh in zip(chips(s), chips(h), strict=True):
                    if list(gs.shape) != [1, 1, rows, width] or list(gh.shape) != [
                        1,
                        1,
                        rows,
                        width,
                    ]:
                        return False, "shape"
                    if not torch.all((gs - want_s).abs() <= 0.01 * want_s.abs() + 1e-3):
                        return (
                            False,
                            f"sum error {float((gs - want_s).abs().max()):.3g}",
                        )
                    if not torch.all((gh - want_h).abs() <= 0.02 * want_h.abs() + 0.02):
                        return (
                            False,
                            f"norm error {float((gh - want_h).abs().max()):.3g}",
                        )
                return True, ""

            res.attempt(f"rows{rows}_w{width}", case)
        if res.correct:
            g = torch.Generator().manual_seed(1)
            x, y = (
                put(mesh, torch.randn(1, 1, 32, 2880, generator=g).bfloat16())
                for _ in range(2)
            )
            gam = put(mesh, gamma_tile_row(torch.ones(2880)))
            res.perf["w2880_us"] = time_op(
                mesh, lambda: add_norm(x, y, gam, 1e-6, ttnn.DRAM_MEMORY_CONFIG)
            ).us


main(body)

"""Hidden checks of Inkling's convolve: prefill, steps that take back rows, snapshots and resume, with other channel
counts, lanes and pass lengths; time one 512-row prefill pass at 2304 and 1024 channels."""

import torch
import ttnn
from _common import TRACE_REGION, Result, main, no_slower, time_op

DIM = 128


def scenario(
    mesh,
    heads: int,
    lanes: int,
    snapshots: int,
    dynamic: int,
    short: int,
    first: int,
    seed: int,
):
    from tt_models.models.inkling2.ops.convolve import (
        TAPS,
        advance,
        convolve,
        state_shape,
    )
    from tt_models.models.inkling2.ops.parts import (
        Span,
        parts_page,
        prefill_parts,
        step_parts,
    )
    from tt_models.models.inkling2.ops.rows import pack_rows, unpack_rows

    g = torch.Generator().manual_seed(seed)
    tokens, channels = 700, heads * DIM
    x = torch.randn(2, tokens, channels, generator=g)
    x[1, :192] = x[0, :192]
    taps = torch.randn(TAPS, channels, generator=g)
    change = torch.randn(2, tokens, heads, TAPS, generator=g) * dynamic
    want = torch.zeros_like(x)
    for lag in range(TAPS):
        past = torch.nn.functional.pad(x, (0, 0, lag, 0))[:, :tokens]
        own = change[..., lag].repeat_interleave(DIM, -1)
        want += past * (taps[lag] + own)

    def put(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    state = put(torch.full(state_shape(lanes, snapshots, channels), 7.0))
    factors = put(taps.view(1, TAPS, 1, channels))
    got = torch.full_like(want, torch.nan)
    # the two lanes of the scenario are the last two of the state
    a, b = lanes - 2, lanes - 1

    def run(spans, rows):
        size = 32 if rows else -(-(spans[0].row + spans[0].count) // 32) * 32
        inputs = torch.randn(1, 1, size, channels, generator=g)
        extra = torch.randn(1, 1, size, 32, generator=g)
        for s in spans:
            lane = 0 if s.lane == a else 1
            at, pos = slice(s.row, s.row + s.count), slice(s.start, s.start + s.count)
            inputs[0, 0, at] = x[lane, pos]
            if dynamic:
                extra[0, 0, at, : heads * TAPS] = change[lane, pos].flatten(1)
        parts = step_parts(spans) if rows else prefill_parts(spans[0])
        page = put(parts_page(parts), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        if rows and short:
            rest = torch.randn(16, channels, generator=g)
            r, i = (
                put(pack_rows(t), layout=ttnn.ROW_MAJOR_LAYOUT)
                for t in (rest, inputs[0, 0, :16])
            )
            out = advance(r, i, state, factors, page, lanes)
            host = unpack_rows(ttnn.to_torch(ttnn.get_device_tensors(out)[1]).float())
            for s in spans:
                lane = 0 if s.lane == a else 1
                at = slice(s.row, s.row + s.count)
                got[lane, s.start : s.start + s.count] = (host - rest)[at]
            return
        moved = put(extra) if dynamic else None
        out = convolve(put(inputs), state, factors, page, lanes, moved)
        host = ttnn.to_torch(ttnn.get_device_tensors(out)[1]).float()[0, 0]
        for s in spans:
            lane = 0 if s.lane == a else 1
            got[lane, s.start : s.start + s.count] = host[s.row : s.row + s.count]

    run([Span(a, 0, first, 0)], None)
    run(
        [Span(a, first, 192 - first + 32, first % 32, save=snapshots - 1, save_at=192)],
        None,
    )
    run([Span(b, 192, 1, 0, resume=snapshots - 1)], None)
    at = [192 + 32, 193]
    for kept in [(1, 8), (8, 3), (3, 1), (8, 8), (2, 5)] * 5:
        saves = 3 if at[0] // 64 > (at[0] - 8) // 64 else -1
        run(
            [
                Span(a, at[0], 8, 0, save=saves, save_at=at[0] // 64 * 64),
                Span(b, at[1], 8, 8),
            ],
            8,
        )
        at = [p + q for p, q in zip(at, kept, strict=True)]
    back = at[0] // 64 * 64
    run([Span(a, back, 40, 0, resume=3)], None)
    worst = 0.0
    for lane, end in enumerate([back + 40, at[1]]):
        error = (got[lane, :end] - want[lane, :end]).norm(dim=-1)[
            (0 if lane == 0 else 192) :
        ]
        worst = max(
            worst, float((error / want[lane, :end].norm(dim=-1).median()).max())
        )
    return worst < 0.02, f"worst relative error {worst:.4f}"


def body(res: Result) -> None:
    from tt_models.common.mesh import open_n300

    with open_n300(TRACE_REGION) as mesh:
        cases = [
            # heads, lanes, snapshots, dynamic, short, first pass
            (2, 2, 9, 0, 0, 130),
            (2, 2, 9, 1, 0, 130),
            (2, 2, 9, 0, 1, 130),
            (4, 3, 5, 1, 0, 64),
            (18, 2, 4, 0, 0, 100),
            (8, 4, 9, 0, 1, 161),
        ]
        for i, (heads, lanes, snapshots, dynamic, short, first) in enumerate(cases):
            res.attempt(
                f"h{heads}_l{lanes}_s{snapshots}_d{dynamic}_short{short}_first{first}",
                lambda h=heads, l=lanes, s=snapshots, d=dynamic, sh=short, f=first, i=i: (
                    scenario(mesh, h, l, s, d, sh, f, 100 + i)
                ),
            )
        if res.correct:
            from tt_models.models.inkling2.ops.convolve import (
                TAPS,
                convolve,
                state_shape,
            )
            from tt_models.models.inkling2.ops.parts import (
                Span,
                parts_page,
                prefill_parts,
            )

            for channels in (2304, 1024):

                def put(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
                    return ttnn.from_torch(
                        t,
                        dtype=dtype,
                        layout=layout,
                        device=mesh,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )

                state = put(torch.zeros(state_shape(4, 8, channels)))
                factors = put(torch.randn(1, TAPS, 1, channels))
                x = put(torch.randn(1, 1, 512, channels))
                page = put(
                    parts_page(prefill_parts(Span(1, 512, 512, 0))),
                    ttnn.uint32,
                    ttnn.ROW_MAJOR_LAYOUT,
                )
                t = time_op(
                    mesh, lambda: convolve(x, state, factors, page, 4), per_trace=4
                )
                res.perf["pass512_us" if channels == 2304 else "pass512_c1024_us"] = (
                    t.us
                )
            no_slower(res, "convolve_prefill")


main(body)

"""Device check of Inkling's convolutions, whose state goes back and resumes from snapshots."""

import pytest
import torch
import ttnn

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

pytestmark = pytest.mark.device
LANES, SNAPSHOTS, HEADS, DIM = 2, 9, 2, 128


@pytest.mark.parametrize(("dynamic", "short"), [(0, 0), (1, 0), (0, 1)])
def test_convolve(mesh: ttnn.MeshDevice, dynamic: int, short: int):
    """Two lanes: prefill, steps that take back rows, and a lane that resumes at the other's snapshot."""
    g = torch.Generator().manual_seed(1)
    tokens, channels = 400, HEADS * DIM
    x = torch.randn(2, tokens, channels, generator=g)
    x[1, :192] = x[0, :192]  # a shared prefix
    taps = torch.randn(TAPS, channels, generator=g)
    change = torch.randn(2, tokens, HEADS, TAPS, generator=g) * dynamic
    want = torch.zeros_like(x)
    for lag in range(TAPS):
        past = torch.nn.functional.pad(x, (0, 0, lag, 0))[:, :tokens]
        own = change[..., lag].repeat_interleave(DIM, -1)
        want += past * (taps[lag] + own)

    def put(
        t: torch.Tensor,
        dtype: ttnn.DataType = ttnn.bfloat16,
        layout: ttnn.Layout = ttnn.TILE_LAYOUT,
    ) -> ttnn.Tensor:
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    state = put(torch.full(state_shape(LANES, SNAPSHOTS, channels), 7.0))
    factors = put(taps.view(1, TAPS, 1, channels))
    got = torch.full_like(want, torch.nan)

    def run(spans: list[Span], rows: int | None) -> None:
        size = 32 if rows else -(-(spans[0].row + spans[0].count) // 32) * 32
        inputs = torch.randn(1, 1, size, channels, generator=g)
        extra = torch.randn(1, 1, size, 32, generator=g)
        for s in spans:
            at, pos = slice(s.row, s.row + s.count), slice(s.start, s.start + s.count)
            inputs[0, 0, at] = x[s.lane, pos]
            extra[0, 0, at, : HEADS * TAPS] = change[s.lane, pos].flatten(1)
        parts = step_parts(spans) if rows else prefill_parts(spans[0])
        page = put(parts_page(parts), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        if rows and short:
            # the op of the decode step, whose tiles have the live rows only
            rest = torch.randn(16, channels, generator=g)
            a, b = (
                put(pack_rows(t), layout=ttnn.ROW_MAJOR_LAYOUT)
                for t in (rest, inputs[0, 0, :16])
            )
            out = advance(a, b, state, factors, page, LANES)
            host = unpack_rows(ttnn.to_torch(ttnn.get_device_tensors(out)[1]).float())
            for s in spans:
                at = slice(s.row, s.row + s.count)
                got[s.lane, s.start : s.start + s.count] = (host - rest)[at]
            return
        moved = put(extra) if dynamic else None
        out = convolve(put(inputs), state, factors, page, LANES, moved)
        host = ttnn.to_torch(ttnn.get_device_tensors(out)[1]).float()[0, 0]
        for s in spans:
            got[s.lane, s.start : s.start + s.count] = host[s.row : s.row + s.count]

    run([Span(0, 0, 130, 0)], None)
    # a snapshot inside the pass, and later one from the state alone
    run([Span(0, 130, 96, 2, save=8, save_at=192)], None)
    run([Span(1, 192, 1, 0, resume=8)], None)
    at = [226, 193]
    for kept in [(1, 8), (8, 3), (3, 1), (8, 8), (2, 5)] * 5:
        saves = 3 if at[0] // 64 > (at[0] - 8) // 64 else -1
        run(
            [
                Span(0, at[0], 8, 0, save=saves, save_at=at[0] // 64 * 64),
                Span(1, at[1], 8, 8),
            ],
            8,
        )
        at = [a + b for a, b in zip(at, kept, strict=True)]
    # the first lane goes back to its last snapshot
    back = at[0] // 64 * 64
    run([Span(0, back, 40, 0, resume=3)], None)
    for lane, end in enumerate(at):
        error = (got[lane, :end] - want[lane, :end]).norm(dim=-1)[
            (0 if lane == 0 else 192) :
        ]
        assert (error / want[lane, :end].norm(dim=-1).median()).max() < 0.02

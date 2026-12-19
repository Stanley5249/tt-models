"""Device check of what a decode step does with the projections of the heads."""

import pytest
import torch
import ttnn

from tt_models.models.inkling2.ops.attend import BLOCK, KV, Cache, Columns
from tt_models.models.inkling2.ops.convolve import TAPS, state_shape
from tt_models.models.inkling2.ops.heads import Limits, prepare_heads
from tt_models.models.inkling2.ops.parts import Span, parts_page, step_parts
from tt_models.models.inkling2.ops.rows import pack_rows, unpack_rows

pytestmark = pytest.mark.device
HEADS, KV_HEADS, DIM = 3, 2, 128
LIMITS = Limits(6.0, 3.0)


def clip(x: torch.Tensor, limit: float) -> torch.Tensor:
    """Rows of at most this length."""
    return x * (limit / x.norm(dim=-1, keepdim=True)).clamp(max=1)


@pytest.mark.parametrize("dynamic", [False, True])
def test_heads(mesh: ttnn.MeshDevice, dynamic: bool):
    """Steps of two lanes that take back some rows, against the definition."""
    g = torch.Generator().manual_seed(1)
    tokens, dt = 100, DIM // 32

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g)

    def put(
        t: torch.Tensor,
        dtype: ttnn.DataType = ttnn.bfloat16,
        layout: ttnn.Layout = ttnn.ROW_MAJOR_LAYOUT,
    ) -> ttnn.Tensor:
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    q = rand(2, tokens, HEADS, DIM) / 2
    r = torch.nn.functional.pad(rand(2, tokens, HEADS, 16), (0, 16))
    tau = rand(tokens).abs() + 1
    kv = rand(2, tokens, 2 * KV_HEADS, DIM) / 2
    factors = rand(TAPS, 2 * KV_HEADS, DIM)
    moved = rand(2, tokens, 2 * KV_HEADS, TAPS) * dynamic
    mixed = torch.zeros_like(kv)
    for lag in range(TAPS):
        past = torch.nn.functional.pad(kv, (0, 0, 0, 0, lag, 0))[:, :tokens]
        mixed += past * (factors[lag] + moved[..., lag, None])
    want = torch.cat(
        [
            clip(mixed[:, :, :KV_HEADS], LIMITS.qk),
            mixed[:, :, KV_HEADS:]
            * torch.rsqrt(
                mixed[:, :, KV_HEADS:].square().mean(-1, keepdim=True) + 1e-6
            ),
        ],
        2,
    )
    wq = clip(q, LIMITS.qk) * DIM**-0.5 * tau[:, None, None]
    wr = clip(r, LIMITS.r) * tau[:, None, None]

    wide, narrow = HEADS * dt, 2 * KV_HEADS * dt
    n = wide + HEADS
    at = Columns(
        HEADS, KV_HEADS, dt, 0, 0, wide, 0,
        n, n + narrow // 2, n + narrow // 2 + 1, n + narrow + 1,
    )  # fmt: skip
    state = put(
        torch.full(state_shape(2, 0, narrow * 32), 7.0), layout=ttnn.TILE_LAYOUT
    )
    taps = put(factors.view(1, TAPS, 1, -1), layout=ttnn.TILE_LAYOUT)
    blocks = 4
    empty = torch.full([blocks * 2 + 1, KV_HEADS, BLOCK, DIM], 1e4)
    cache = Cache(
        *(put(empty, KV, ttnn.TILE_LAYOUT) for _ in range(2)), group=0, local=True
    )
    table = torch.zeros(1, 1, 2, 8, dtype=torch.int32)
    table[0, 0, :, :blocks] = 1 + torch.randperm(2 * blocks, generator=g).view(2, -1)
    pages = put(table, ttnn.uint32)
    places = [0, 0]
    while max(places) + 8 <= tokens:
        spans = [Span(i, p, 8, 8 * (1 - i)) for i, p in enumerate(places)]
        x, scales = rand(16, (n + narrow + 2) * 32), torch.ones(32)
        for s in spans:
            rows, where = slice(s.row, s.row + 8), slice(s.start, s.start + 8)
            change = torch.zeros(8, 2, 32)
            change[:, :, : KV_HEADS * TAPS] = moved[s.lane, where].view(8, 2, -1)
            pieces = [q[s.lane, where], r[s.lane, where]]
            for i in range(2):
                heads = slice(i * KV_HEADS, (i + 1) * KV_HEADS)
                pieces += [kv[s.lane, where, heads], change[:, i]]
            x[rows] = torch.cat([t.flatten(1) for t in pieces], 1)
            scales[rows] = tau[where]
        out = prepare_heads(
            put(pack_rows(x)),
            at,
            LIMITS,
            cache,
            state,
            taps,
            put(parts_page(step_parts(spans)), ttnn.uint32),
            pages,
            2,
            put(scales.view(1, 1, 1, -1), ttnn.float32),
            change=dynamic,
        )
        host = unpack_rows(ttnn.to_torch(ttnn.get_device_tensors(out)[1]).float())
        for s in spans:
            rows, where = slice(s.row, s.row + 8), slice(s.start, s.start + 8)
            got = host[rows, : wide * 32].view(8, HEADS, DIM)
            assert (got - wq[s.lane, where]).norm() < 0.01 * wq[s.lane, where].norm()
            got = host[rows, wide * 32 :].view(8, HEADS, 32)
            assert (got - wr[s.lane, where]).norm() < 0.01 * wr[s.lane, where].norm()
        places = [p + int(torch.randint(1, 9, [1], generator=g)) for p in places]
    for stream, buffer in enumerate((cache.k, cache.v)):
        host = ttnn.to_torch(ttnn.get_device_tensors(buffer)[0]).float()
        for lane, end in enumerate(places):
            got = host[table[0, 0, lane, :blocks].long()].transpose(1, 2).flatten(0, 1)
            heads = slice(stream * KV_HEADS, (stream + 1) * KV_HEADS)
            expected = want[lane, :end, heads]
            error = (got[:end] - expected).norm(dim=-1) / expected.norm(dim=-1)
            assert error.max() < 0.02

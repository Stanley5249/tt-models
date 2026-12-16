"""Device check of Inkling's relative attention against the definition."""

from itertools import pairwise

import pytest
import torch
import ttnn

from tt_models.models.inkling2.ops.attend import (
    KV,
    Ring,
    attend,
    distance_table,
    parts_page,
    span,
    step,
    store,
)

pytestmark = pytest.mark.device
HEADS, SHARED, DIM, D_REL = 2, 3, 128, 16
PASS = 256


def expected(
    q: torch.Tensor,
    r: torch.Tensor,
    sink: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    *,
    local: bool,
) -> torch.Tensor:
    """The attention of whole sequences: q [QH, T, D], k and v [KH, T, D]."""
    tokens = q.shape[1]
    k, v = (t.repeat_interleave(SHARED, 0) for t in (k, v))
    distance = torch.arange(tokens)[:, None] - torch.arange(tokens)
    near = (distance >= 0) & (distance < bias.shape[1])
    rel = (r @ bias).gather(
        2, distance.clamp(0, bias.shape[1] - 1).expand(q.shape[0], -1, -1)
    )
    scores = q @ k.transpose(1, 2) + rel * near
    scores = scores.masked_fill(~near if local else distance < 0, -torch.inf)
    both = torch.cat([scores, sink[..., None]], -1).softmax(-1)
    return both[..., :-1] @ v


@pytest.mark.parametrize("local", [True, False])
def test_attend(mesh: ttnn.MeshDevice, local: bool):
    """Passes of a sequence that outgrows the window, in the second slot of a ring that wraps."""
    g = torch.Generator().manual_seed(1)
    tokens = 6 * PASS

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g)

    q = torch.nn.functional.normalize(rand(HEADS * SHARED, tokens, DIM), dim=-1) * 2
    k = torch.nn.functional.normalize(rand(HEADS, tokens, DIM), dim=-1) * 22
    q = q + k.repeat_interleave(SHARED, 0).roll(300, 1) / 22  # something to find
    r, v = rand(HEADS * SHARED, tokens, D_REL), rand(HEADS, tokens, DIM)
    bias, sink = rand(D_REL, 1024) / 4, rand(HEADS * SHARED, tokens) * 3 + 5
    want = expected(q, r, sink, k, v, bias, local=local)

    def put(x: torch.Tensor, dtype: ttnn.DataType = ttnn.bfloat16) -> ttnn.Tensor:
        return ttnn.from_torch(
            x,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    table = put(distance_table(bias, local=local)[None, None], KV)
    ones = put(torch.ones(1, 1, 32, 32), KV)
    size = 1024 + 32 + PASS if local else tokens
    ring = Ring.allocate(mesh, 2, HEADS, size, DIM, local=local)
    # passes of whole and of partial tiles, then single tokens
    ends = [PASS, 2 * PASS, 3 * PASS - 45, 4 * PASS - 50, 1200, 1440, tokens - 40]
    passes = [(a, b, span(1, a, b)) for a, b in pairwise([0, *ends])]
    passes += [(p, p + 1, step([-1, p])) for p in range(ends[-1], tokens)]
    got = []
    for start, end, parts in passes:
        one = end - start == 1
        base = start - 1 if one else start // 32 * 32
        size = 32 if one else -(-end // 32) * 32 - base

        def rows(x: torch.Tensor, base: int = base, size: int = size) -> torch.Tensor:
            """The rows of the pass, with noise where no token is."""
            out = torch.randn(1, x.shape[0], size, x.shape[2], generator=g) * 9
            part = x[:, max(base, 0) : base + size]
            out[0, :, : part.shape[1]] = part
            return out

        pad = torch.zeros(HEADS * SHARED, tokens, 32 - D_REL)
        page = ttnn.from_torch(
            parts_page(parts),
            dtype=ttnn.uint32,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        store(ring, put(rows(k), KV), put(rows(v), KV), page)
        out = attend(
            put(rows(q)),
            put(rows(torch.cat([r, pad], -1))),
            put(rows(sink[..., None])),
            ring,
            table,
            ones,
            page,
            single=one,
        )
        host = ttnn.to_torch(ttnn.get_device_tensors(out)[1]).float()[0]
        got.append(host[:, start - base : end - base])
    error = (torch.cat(got, 1) - want).norm(dim=-1) / want.norm(dim=-1)
    # Rounding to the formats alone gives 0.0075 and 0.093.
    assert error.median() < 0.01
    assert error.max() < 0.12

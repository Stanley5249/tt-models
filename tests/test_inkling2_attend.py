"""Device check of Inkling's relative attention against the definition."""

import pytest
import torch
import ttnn

from tt_models.models.inkling2.ops.attend import KV, Ring, attend, distance_table, store

pytestmark = pytest.mark.device
HEADS, SHARED, DIM, D_REL = 2, 3, 128, 16
PASS = 256


def expected(q, r, sink, k, v, bias, *, local: bool) -> torch.Tensor:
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
    got = []
    for at in range(0, tokens, PASS):
        rows = slice(at, at + PASS)
        pad = torch.zeros(1, HEADS * SHARED, PASS, 32 - D_REL)
        store(ring, put(k[None, :, rows], KV), put(v[None, :, rows], KV), 1, at)
        out = attend(
            put(q[None, :, rows]),
            put(torch.cat([r[None, :, rows], pad], -1)),
            put(sink[None, :, rows, None]),
            ring,
            table,
            ones,
            1,
            at,
        )
        got.append(ttnn.to_torch(ttnn.get_device_tensors(out)[1]).float()[0])
    error = (torch.cat(got, 1) - want).norm(dim=-1) / want.norm(dim=-1)
    assert error.median() < 0.01
    assert error.max() < 0.05

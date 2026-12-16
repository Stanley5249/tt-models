"""Device check of the one-program sublayer input against the definition."""

import pytest
import torch
import ttnn

from tt_models.common.ops.norm import gamma_tile_row
from tt_models.models.inkling2.ops.read import Message, Read, read

pytestmark = pytest.mark.device
HIDDEN, USERS = 2304, 4


def rms(x: torch.Tensor) -> torch.Tensor:
    """Rows with a mean square of one."""
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def columns(queries: torch.Tensor) -> torch.Tensor:
    """[Q, H] -> [1, 1, H, 32 Q] with query q in column 32 q."""
    out = torch.zeros(1, 1, HIDDEN, 32 * len(queries))
    out[0, 0, :, ::32] = queries.T
    return out


def mixed(sources: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Sources [S, T, H] weighted by a softmax over S."""
    return ((sources @ query).softmax(0)[..., None] * sources).sum(0)


@pytest.mark.parametrize(
    ("blocks", "bank", "streams"), [(1, 0, 1), (4, 0, 3), (2, 2, 3)]
)
def test_read(mesh: ttnn.MeshDevice, blocks: int, bank: int, streams: int):
    """Streams with and without loop messages."""
    g = torch.Generator().manual_seed(1)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g)

    def put(x: torch.Tensor, memory: ttnn.MemoryConfig) -> ttnn.Tensor:
        return ttnn.from_torch(
            x.view(1, 1, *x.shape[-2:]),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=memory,
        )

    l1, dram = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
    sources = [rms(rand(32, HIDDEN)) for _ in range(blocks)] + [rand(32, HIDDEN) * 5]
    messages = [rms(rand(32, HIDDEN)) for _ in range(bank)]
    queries, message_queries = rand(streams, HIDDEN) / 48, rand(streams, HIDDEN) / 48
    weights = [rand(HIDDEN) * 0.2 + 1 for _ in range(streams)]
    downs = [rand(2 * HIDDEN, 64) / 60 for _ in range(streams)]
    ups = [rand(64, 2 * HIDDEN) / 8 for _ in range(streams)]
    dest = [mixed(torch.stack([*sources[:-1], rms(sources[-1])]), q) for q in queries]
    want = []
    for i, x in enumerate(dest):
        if bank:
            m = mixed(torch.stack(messages), message_queries[i])
            change = torch.tanh(torch.cat([rms(x), rms(m)], -1) @ downs[i] @ ups[i])
            x = x + change[:, :HIDDEN] * x + change[:, HIDDEN:] * m
        want.append(rms(x) * weights[i])
    asked = put(columns(message_queries), dram)
    outs = read(
        [put(x, l1) for x in sources],
        [put(x, l1) for x in messages] or None,
        put(columns(queries), dram),
        [
            Read(
                i,
                put(gamma_tile_row(weights[i]), dram),
                Message(asked, i, put(downs[i], dram), put(ups[i], dram))
                if bank
                else None,
            )
            for i in range(streams)
        ],
        USERS,
    )
    for out, expected in zip(outs, want, strict=True):
        for chip in ttnn.get_device_tensors(out):
            got = ttnn.to_torch(chip).float()[0, 0, :USERS]
            error = (got - expected[:USERS]).norm(dim=-1) / expected[:USERS].norm(
                dim=-1
            )
            assert error.max() < 0.01

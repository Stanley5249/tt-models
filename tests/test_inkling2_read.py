"""Device check of the one-program sublayer input against the definition."""

import pytest
import torch
import ttnn

from tt_models.common.ops.norm import gamma_tile_row
from tt_models.models.inkling2.ops.read import Message, Read, read
from tt_models.models.inkling2.ops.rows import pack_rows, unpack_rows

pytestmark = pytest.mark.device
HIDDEN = 2304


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
    ("blocks", "bank", "streams", "rows"),
    [
        (0, 0, 1, 8),
        (1, 0, 1, 4),
        (4, 0, 3, 16),
        (2, 2, 3, 8),
        (2, 2, 3, 2),
        (2, 0, 1, 32),
        (2, 2, 3, 32),
        (3, 3, 3, 256),
        (3, 0, 1, 256),
    ],
)
def test_read(mesh: ttnn.MeshDevice, blocks: int, bank: int, streams: int, rows: int):
    """Streams with and without loop messages, of a step and of a prefill pass."""
    g = torch.Generator().manual_seed(1)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g)

    def put(
        x: torch.Tensor,
        dtype: ttnn.DataType = ttnn.bfloat16,
        layout: ttnn.Layout = ttnn.TILE_LAYOUT,
        memory: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
    ) -> ttnn.Tensor:
        return ttnn.from_torch(
            x.view(1, 1, *x.shape[-2:]),
            dtype=dtype,
            layout=layout,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=memory,
        )

    def short(x: torch.Tensor) -> ttnn.Tensor:
        if rows >= 32:
            return put(x)
        layout, memory = ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG
        return put(pack_rows(x), layout=layout, memory=memory)

    sources = [rms(rand(rows, HIDDEN)) for _ in range(blocks)] + [
        rand(rows, HIDDEN) * 5
    ]
    messages = [rms(rand(rows, HIDDEN)) for _ in range(bank)]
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
    asked = put(columns(message_queries))
    outs = read(
        [short(x) for x in sources],
        [short(x) for x in messages] or None,
        put(columns(queries)),
        [
            Read(
                i,
                put(gamma_tile_row(weights[i])),
                Message(
                    asked,
                    i,
                    put(downs[i], ttnn.bfloat8_b),
                    put(ups[i], ttnn.bfloat8_b),
                )
                if bank
                else None,
            )
            for i in range(streams)
        ],
    )
    for out, expected in zip(outs, want, strict=True):
        for chip in ttnn.get_device_tensors(out):
            got = ttnn.to_torch(chip).float()
            got = got[0, 0] if rows >= 32 else unpack_rows(got)
            error = (got - expected).norm(dim=-1) / expected.norm(dim=-1)
            assert error.max() < 0.02

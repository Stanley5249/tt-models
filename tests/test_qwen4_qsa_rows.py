"""Device check of the indexer cache writes (`qsa.write_rows`, `qsa.pack_keys`) in BF16 and BFP8.

Each cache holds what the host packer gives for the cache with those rows written: BFP rounds each
face row of 16 values on its own.
"""

import pytest
import torch
import ttnn

from tt_models.models.qwen4.ops import qsa

pytestmark = pytest.mark.device

TILE_ROWS, DIM = 6, qsa.KEY_DIM


def put(
    mesh: ttnn.MeshDevice,
    t: torch.Tensor,
    dtype: ttnn.DataType,
    layout: ttnn.Layout = ttnn.TILE_LAYOUT,
):
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=layout,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def back(t: ttnn.Tensor):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def expected(
    mesh: ttnn.MeshDevice,
    cache: torch.Tensor,
    dtype: ttnn.DataType,
    writes: list[tuple[int, torch.Tensor]],
):
    """The cache as the host packs it, with `writes` (row, values) applied."""
    want = back(put(mesh, cache, dtype)).clone()
    for row, values in writes:
        want[row // 32, 0, row % 32] = values.bfloat16().float()
    return back(put(mesh, want, dtype))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
def test_write_rows(mesh: ttnn.MeshDevice, dtype: ttnn.DataType):
    g = torch.Generator().manual_seed(0)
    src = torch.randn(1, 1, 64, DIM, generator=g)
    src[0, 0, :, 7] *= 30  # an outlier the others of its face row round under
    cache = torch.randn(TILE_ROWS, 1, 32, DIM, generator=g)
    rows = [5, 6, 7, -1, 40, 41, 100, 17, 18, 150, *range(60, 70)]
    rows += [-1] * (40 - len(rows)) + [33]
    device_cache = put(mesh, cache, dtype)
    qsa.write_rows(mesh, put(mesh, src, ttnn.bfloat16), rows, device_cache)
    writes = [(r, src[0, 0, i]) for i, r in enumerate(rows) if r >= 0]
    assert torch.equal(back(device_cache), expected(mesh, cache, dtype, writes))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
def test_pack_keys(mesh: ttnn.MeshDevice, dtype: ttnn.DataType):
    """Row u is the key of the group that pos[u] completes, in block pos / 64 of table row u."""
    g = torch.Generator().manual_seed(1)
    src = torch.randn(1, 1, 32, DIM, generator=g)
    cache = torch.randn(TILE_ROWS, 1, 32, DIM, generator=g)
    rows = 8
    pos = [3, 4, 7, 67, 131, -1, 135, 66]  # two lanes of four rows
    table = torch.zeros(rows, 8, dtype=torch.int32)
    table[:4, :3] = torch.tensor([3, 8, 5])
    table[4:, :3] = torch.tensor([2, 4, 9])
    device_cache = put(mesh, cache, dtype)
    qsa.pack_keys(
        ttnn.CoreCoord(0, 0),
        put(mesh, src, ttnn.bfloat16),
        put(
            mesh,
            torch.tensor([pos], dtype=torch.int32),
            ttnn.int32,
            ttnn.ROW_MAJOR_LAYOUT,
        ),
        put(mesh, table, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        device_cache,
        rows,
    )
    writes = []
    for u, p in enumerate(pos):
        if p >= 0 and p % 4 == 3:
            block = int(table[u, p // 64])
            writes.append((qsa.cache_row(block, p // 4 % 16), src[0, 0, u]))
    assert torch.equal(back(device_cache), expected(mesh, cache, dtype, writes))

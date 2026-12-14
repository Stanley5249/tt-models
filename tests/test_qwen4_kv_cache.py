"""Device check of the K and V cache updates in different types (`ops/kv_cache.py`): decode rows,
prefill rows, and the row shift of the prefill pass.

The rows land where ttnn's fused update puts them, and each cache holds what the host packer gives
for the cache with those rows written: BFP rounds each face row of 16 values on its own.
"""

import pytest
import torch
import ttnn

from tt_models.common.ops.heads import heads_memory_config
from tt_models.common.ops.placement import Placement
from tt_models.common.ops.program import grid_cores
from tt_models.models.qwen4.ops.kv_cache import fill_kv, shift_rows, write_kv

pytestmark = pytest.mark.device

BLOCKS, WIDTH, DIM = 12, 8, 256


def put(
    mesh: ttnn.MeshDevice,
    t: torch.Tensor,
    dtype: ttnn.DataType,
    layout: ttnn.Layout = ttnn.TILE_LAYOUT,
    memory: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
):
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=layout,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=memory,
    )


def back(t: ttnn.Tensor):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


@pytest.mark.parametrize(
    ("k_type", "v_type"),
    [
        (ttnn.bfloat8_b, ttnn.bfloat4_b),
        (ttnn.bfloat16, ttnn.bfloat8_b),
        (ttnn.bfloat8_b, ttnn.bfloat8_b),
    ],
)
@pytest.mark.parametrize("rows", [1, 4])
def test_write_kv(
    mesh: ttnn.MeshDevice, k_type: ttnn.DataType, v_type: ttnn.DataType, rows: int
):
    place = Placement(mesh)
    lanes = 2
    g = torch.Generator().manual_seed(rows)
    # lane 0 crosses a tile row and a block; lane 1 skips its second row; lane 1's rows past
    # its table are skipped too
    pos = {1: [70, 33], 4: [60, 63, 64, 65, 31, -1, 32, WIDTH * 64]}[rows]
    tables = torch.tensor([[3, 1, 7, 2, 5, 6, 8, 9], [4, 10, 11, 0, 0, 0, 0, 0]])
    rows_in = torch.randn(lanes * rows, 2, DIM, generator=g)  # [row, k / v, dim]
    rows_in[:, :, 5] *= 40  # an outlier the others of its face row round under
    caches = [torch.randn(BLOCKS, 1, 64, DIM, generator=g) for _ in range(2)]
    device_caches = [
        put(mesh, c, t) for c, t in zip(caches, (k_type, v_type), strict=True)
    ]
    inputs = []
    for i in range(2):
        x = torch.zeros(1, lanes, rows * 32, DIM)
        for b in range(lanes):
            for j in range(rows):
                x[0, b, 32 * j] = rows_in[b * rows + j, i]
        memory = heads_memory_config(place, lanes, DIM, i * lanes, rows)
        inputs.append(put(mesh, x, ttnn.bfloat16, memory=memory))
    write_kv(
        place,
        inputs[0],
        inputs[1],
        device_caches[0],
        device_caches[1],
        put(
            mesh,
            torch.tensor(pos, dtype=torch.int32),
            ttnn.int32,
            ttnn.ROW_MAJOR_LAYOUT,
        ),
        put(mesh, tables.to(torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        rows,
    )
    for i, dtype in enumerate((k_type, v_type)):
        # the cache as the host packs it
        want = back(put(mesh, caches[i], dtype)).clone()
        for b in range(lanes):
            for j in range(rows):
                p = pos[b * rows + j]
                if p < 0 or p // 64 >= WIDTH:
                    continue
                want[tables[b, p // 64], 0, p % 64] = rows_in[
                    b * rows + j, i
                ].bfloat16()
        want = back(put(mesh, want, dtype))
        got = back(device_caches[i])
        assert torch.equal(got, want), f"cache {i}: {(got != want).sum()} values differ"


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b])
@pytest.mark.parametrize(
    ("size", "first", "n"), [(128, 0, 128), (128, 70, 57), (256, 1000, 200)]
)
def test_fill_kv(
    mesh: ttnn.MeshDevice, dtype: ttnn.DataType, size: int, first: int, n: int
):
    """Rows 0 .. n of a pass land at positions first .. through the table; the cached rows around
    them keep their values."""
    g = torch.Generator().manual_seed(first)
    width = 24
    table = torch.randperm(width, generator=g).to(torch.int32)[None] + 1
    cache = torch.randn(width + 2, 1, 64, DIM, generator=g)
    rows = torch.randn(1, 1, size, DIM, generator=g)
    rows[..., 5] *= 40
    device_cache = put(mesh, cache, dtype)
    fill_kv(
        grid_cores(mesh),
        put(mesh, rows, ttnn.bfloat16),
        device_cache,
        put(mesh, table, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        first,
        n,
    )
    want = back(put(mesh, cache, dtype)).clone()
    for i in range(n):
        p = first + i
        want[table[0, p // 64], 0, p % 64] = rows[0, 0, i].bfloat16()
    want = back(put(mesh, want, dtype))
    got = back(device_cache)
    assert torch.equal(got, want), f"{(got != want).sum()} values differ"


@pytest.mark.parametrize(
    ("src0", "dst0", "count"), [(0, 40, 128), (40, 0, 128), (37, 0, 9)]
)
def test_shift_rows(mesh: ttnn.MeshDevice, src0: int, dst0: int, count: int):
    g = torch.Generator().manual_seed(src0 + dst0)
    src = torch.randn(1, 3, 192, DIM, generator=g)
    rows = 192 if count == 128 else 64
    out = shift_rows(
        grid_cores(mesh),
        put(mesh, src, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        rows,
        src0,
        dst0,
        count,
    )
    want = torch.zeros(1, 3, rows, DIM)
    want[:, :, dst0 : dst0 + count] = src[:, :, src0 : src0 + count].bfloat16().float()
    assert torch.equal(back(out), want)

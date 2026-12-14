"""Device check of the indexer's decode top-k (`qsa.select`) against a host top-k.

A row keeps every visible group up to `qsa.TOPK` of them, and beyond that the `qsa.TOPK` largest
scores, with negative scores as zero and ties to the lower group.
"""

import pytest
import torch
import ttnn

from tt_models.common.ops.placement import Placement
from tt_models.models.qwen4.ops import qsa

pytestmark = pytest.mark.device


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


def expected(scores: torch.Tensor, row: int, blocks: int, pos: int) -> list[int]:
    vis = (pos + 1) // 4 if pos >= 0 else 0
    keys = scores.flatten()[row * blocks * qsa.SLOTS :][:vis].view(torch.int32).long()
    keys = torch.where(keys < 0, 0, keys)  # negative floats and -0.0 are zero
    order = sorted(range(vis), key=lambda g: (-int(keys[g]), g))
    return sorted(order[: qsa.TOPK])


@pytest.mark.parametrize(
    ("rows", "positions", "levels"),
    [
        (1, [190_000], 0),
        (4, [70_000, 70_001, 70_002, 70_003], 0),
        (4, [1500, 1501, 2051, 2100], 7),
        (16, [i * 9000 + 3 for i in range(16)], 0),
        (16, [i * 9000 + 3 for i in range(16)], 3),
    ],
)
def test_select(mesh: ttnn.MeshDevice, rows: int, positions: list[int], levels: int):
    """`levels` > 0 rounds the scores to that many values, for ties at the threshold."""
    g = torch.Generator().manual_seed(rows + levels)
    blocks = -(-max(positions) // 64) + 1
    scores = torch.randn(qsa.score_pages(rows, blocks), generator=g).abs() * 3 - 0.5
    if levels:
        scores = (scores * levels).round() / levels
    scores[scores == 0] = -0.0
    place = Placement(mesh)
    cores = place.cores(place.grid.x * place.grid.y)
    per_row = len(cores) // rows
    seg = qsa.seg_ints()
    sel = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, per_row * seg]),
        ttnn.int32,
        ttnn.ROW_MAJOR_LAYOUT,
        mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    pos = put(
        mesh,
        torch.tensor(positions, dtype=torch.int32),
        ttnn.int32,
        ttnn.ROW_MAJOR_LAYOUT,
    )
    qsa.select(
        mesh,
        cores[: per_row * rows],
        put(mesh, scores, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
        pos,
        sel,
        rows,
        blocks,
    )
    got = ttnn.to_torch(ttnn.get_device_tensors(sel)[0]).reshape(rows, per_row, seg)
    for r in range(rows):
        ids = [int(i) for s in got[r] for i in s[1 : 1 + int(s[0])]]
        want = expected(scores, r, blocks, positions[r])
        assert sorted(ids) == want, f"row {r}"


@pytest.mark.parametrize(
    ("first", "zeros", "levels"),
    [
        (60_000, 0.0, 0),
        (60_000, 0.97, 0),
        (60_000, 1.0, 0),
        (60_000, 0.0, 3),
        (1500, 0.0, 0),
    ],
)
def test_prefill_select(mesh: ttnn.MeshDevice, first: int, zeros: float, levels: int):
    """The rows of a chunk at positions first + row; past `count` they are padding."""
    from tt_models.common.ops.program import grid_cores

    rows, count = 96, 90
    g = torch.Generator().manual_seed(int(zeros * 100) + levels)
    groups = (first + count) // 4
    G = -(-groups // 32) * 32
    scores = torch.randn(rows, G, generator=g).clamp(min=0) ** 2
    if levels:
        scores = (scores * levels).round() / levels
    scores[torch.rand(rows, G, generator=g) < zeros] = 0
    scores[:, ::7] *= -1  # negative scores and -0.0 count as zero
    seg = qsa.seg_ints()
    sel = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, seg]),
        ttnn.int32,
        ttnn.ROW_MAJOR_LAYOUT,
        mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    qsa.prefill_select(
        grid_cores(mesh), put(mesh, scores, ttnn.float32), sel, first, count, 0
    )
    got = ttnn.to_torch(ttnn.get_device_tensors(sel)[0])
    for r in range(count):
        vis = (first + r + 1) // 4
        keys = scores[r, :vis].contiguous().view(torch.int32).long()
        keys = torch.where(keys < 0, 0, keys)
        order = sorted(range(vis), key=lambda i: (-int(keys[i]), i))
        want = sorted(order[: qsa.TOPK])
        n = int(got[r, 0])
        assert got[r, 1 : 1 + n].tolist() == want, f"row {r}"

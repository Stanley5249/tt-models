"""Device check of the indexer's decode top-k (`qsa.select`) against a host top-k.

A row keeps every visible group up to `qsa.TOPK` of them, and beyond that the `qsa.TOPK` largest
scores, with negative scores as zero and ties to the lower group.
"""

import pytest
import torch
import ttnn

from tt_models.common.mesh import open_n300
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.qwen4.ops import qsa

pytestmark = pytest.mark.device


@pytest.fixture
def mesh():
    with open_n300() as m:
        yield m


def put(mesh, t, dtype, layout=ttnn.TILE_LAYOUT):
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
def test_select(mesh, rows, positions, levels):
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

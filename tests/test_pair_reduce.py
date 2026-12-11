"""Device check of the all-reduce between the two chips of an N300 (`gemma4/ops/pair_reduce.py`)."""

import pytest
import torch
import ttnn

from tt_models.common.mesh import open_n300
from tt_models.models.gemma4.ops.pair_reduce import pair_reduce
from tt_models.models.gemma4.ops.placement import Placement

pytestmark = pytest.mark.device


@pytest.mark.parametrize(("rows", "cols"), [(32, 2048), (64, 512), (1024, 2048)])
def test_pair_reduce(rows, cols):
    g = torch.Generator().manual_seed(rows)
    parts = torch.randn(2, rows, cols, generator=g).bfloat16()
    with open_n300() as mesh:
        place = Placement(mesh)
        x = ttnn.from_torch(
            parts.reshape(2, 1, rows, cols),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x = ttnn.reshape(x, [1, 1, rows, cols])
        out = pair_reduce(place, x, ttnn.DRAM_MEMORY_CONFIG)
        got = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)]
    # the adders round the bf16 sum their own way: within one unit in the last place
    want = parts[0].float() + parts[1].float()
    assert torch.equal(got[0], got[1])
    err = (got[0].reshape(rows, cols) - want).abs()
    assert torch.all(err <= want.abs() * 2**-7 + 1e-6)

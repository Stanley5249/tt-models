"""Device check of the all-reduce between the two chips of an N300 (`common/ops/pair_reduce.py`)."""

import pytest
import torch
import ttnn

from tt_models.common.ops.pair_reduce import pair_reduce
from tt_models.common.ops.placement import Placement

pytestmark = pytest.mark.device


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
@pytest.mark.parametrize(
    ("rows", "cols"), [(32, 2048), (32, 2304), (64, 512), (1024, 2048)]
)
def test_pair_reduce(mesh: ttnn.MeshDevice, rows: int, cols: int, dtype: ttnn.DataType):
    g = torch.Generator().manual_seed(rows)
    parts = torch.randn(2, rows, cols, generator=g).bfloat16()
    place = Placement(mesh)
    x = ttnn.from_torch(
        parts.reshape(2, 1, rows, cols),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    x = ttnn.reshape(x, [1, 1, rows, cols])
    if dtype == ttnn.bfloat8_b:
        # what the device holds
        sent = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(x)]
        parts = torch.stack(sent).reshape(2, rows, cols)
    out = pair_reduce(place, x)
    got = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)]
    # the adders round the bf16 sum their own way: within one unit in the last place
    want = parts[0].float() + parts[1].float()
    assert torch.equal(got[0], got[1])
    err = (got[0].reshape(rows, cols) - want).abs()
    assert torch.all(err <= want.abs() * 2**-7 + 1e-6)

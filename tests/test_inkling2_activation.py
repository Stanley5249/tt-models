"""Check Inkling's raw-gate sigmoid and both softcaps against FP32 PyTorch."""

import os
from collections.abc import Iterator

import pytest
import torch
import ttnn

from tt_models.common.mesh import open_n300
from tt_models.models.inkling2.activation import softcapped_swiglu


@pytest.fixture(scope="module")
def activation_mesh() -> Iterator[ttnn.MeshDevice]:
    if not os.environ.get("TT_METAL_SIMULATOR"):
        with open_n300() as mesh:
            yield mesh
        return
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, ttnn.get_num_devices()))
    try:
        yield mesh
    finally:
        ttnn.close_mesh_device(mesh)


@pytest.mark.device
@pytest.mark.parametrize(
    ("rows", "cols", "scale"), [(1, 32, 1), (32, 576, 3), (65, 1152, 40)]
)
def test_inkling_swiglu(
    activation_mesh: ttnn.MeshDevice, rows: int, cols: int, scale: int
) -> None:
    rng = torch.Generator().manual_seed(17)
    gate = (scale * torch.randn((rows, cols), generator=rng)).bfloat16()
    up = (scale * torch.randn((rows, cols), generator=rng)).bfloat16()
    # Cancelled tails distinguish a stable raw sigmoid from 0.5 * (1 + tanh(g/2)).
    gate[0, :8] = torch.tensor([-80, -25, -18, -8, 0, 4, 25, 80], dtype=gate.dtype)
    up[0, :8] = 25
    opts = {
        "device": activation_mesh,
        "layout": ttnn.TILE_LAYOUT,
        "mesh_mapper": ttnn.ReplicateTensorToMesh(activation_mesh),
    }
    g, u = gate.float(), up.float()
    expected = (
        4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
    ).bfloat16()
    got = softcapped_swiglu(ttnn.from_torch(gate, **opts), ttnn.from_torch(up, **opts))
    for tensor in ttnn.get_device_tensors(got):
        actual = ttnn.to_torch(tensor)
        # SFPU rounds some values in the extreme negative sigmoid tail to zero.
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=2e-36)
        assert torch.isfinite(actual).all()

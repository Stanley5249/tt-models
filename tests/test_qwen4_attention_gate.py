"""Check the short-tile attention gate and the last partial group of heads."""

import pytest
import torch
import ttnn

from tt_models.common.mesh import open_n300
from tt_models.models.gemma4.ops.heads import concat_heads
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.qwen4.ops.hyper import from_row_tiles, to_row_tiles


@pytest.mark.device
def test_concat_gates_each_token_and_head():
    heads, dim, offset = 7, 256, 3
    rng = torch.Generator().manual_seed(17)
    with open_n300() as mesh:
        place = Placement(mesh)
        mapper = ttnn.ReplicateTensorToMesh(mesh)
        for rows in (1, 2, 4, 8, 32):
            values = torch.randn(1, rows, 32, dim, generator=rng, dtype=torch.bfloat16)
            gates = (
                torch.randint(
                    -1, 2, (rows, offset * 32 + heads * dim), generator=rng
                ).bfloat16()
                * 64
            )
            x = ttnn.from_torch(
                values, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=mapper
            )
            g = ttnn.from_torch(
                to_row_tiles(gates),
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                mesh_mapper=mapper,
            )
            out = concat_heads(place, x, heads, rows, g, offset)
            both = ttnn.to_torch(
                out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)
            )
            want = (
                values[0, :, :heads].reshape(rows, -1)
                * gates[:, offset * 32 :].sigmoid()
            )
            for chip in both:
                torch.testing.assert_close(
                    from_row_tiles(chip, rows), want, rtol=0, atol=1e-20
                )

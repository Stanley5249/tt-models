"""Device check of the router whose experts are ranked by a biased sigmoid."""

import pytest
import torch
import ttnn

from tt_models.common.ops.placement import Placement
from tt_models.common.ops.router import PARTS, DecodeRouter, router_shards
from tt_models.models.inkling2.ops.rows import pack_rows

pytestmark = pytest.mark.device
HIDDEN, EXPERTS, COLUMNS, TOP_K, SCALE = 2304, 128, 160, 8, 1.5


@pytest.mark.parametrize("rows", [8, 16])
def test_router(mesh: ttnn.MeshDevice, rows: int):
    """The weights of the selected experts and their list, with an idle row."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(rows, HIDDEN, generator=g)
    w = torch.randn(HIDDEN, EXPERTS, generator=g) / 20
    bias = torch.randn(EXPERTS, generator=g) / 4
    sigmoid = (x @ w).sigmoid()
    ids = (sigmoid + bias).topk(TOP_K).indices.sort().values
    picked = sigmoid.gather(1, ids)
    want = picked / picked.sum(-1, keepdim=True) * SCALE
    place = Placement(mesh)

    def put(
        t: torch.Tensor,
        dtype: ttnn.DataType = ttnn.bfloat16,
        layout: ttnn.Layout = ttnn.ROW_MAJOR_LAYOUT,
        memory: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
    ) -> ttnn.Tensor:
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=memory,
        )

    shards = router_shards(w, 1)
    shard = place.shard_memory_config(HIDDEN // 32 // PARTS)
    positions = torch.arange(32, dtype=torch.int32).view(1, 1, 1, -1)
    positions[..., 1] = -1
    router = DecodeRouter(
        put(pack_rows(x)),
        put(shards, layout=ttnn.TILE_LAYOUT, memory=shard),
        put(torch.full((1, 1, 1, COLUMNS), SCALE)),
        put(positions, ttnn.int32),
        TOP_K,
        ranked=EXPERTS,
        listed=EXPERTS + 1,
        bias=put(bias.view(1, 1, 1, -1), ttnn.float32, ttnn.TILE_LAYOUT),
        cores=[place.cores(4 + rows)] * 2,
    )
    place.run([*router.io(), router.out], lambda chip, *_: router.program(place, chip))
    for chip in ttnn.get_device_tensors(router.out):
        host = ttnn.to_torch(chip)[0, 0]
        raw = host.view(torch.int16)
        for row in range(rows):
            if row == 1:
                assert not host[row].any()
                continue
            assert raw[row, EXPERTS + 1] == TOP_K
            listed = raw[row, EXPERTS + 2 : EXPERTS + 2 + TOP_K].sort().values
            assert torch.equal(listed.long(), ids[row])
            got = host[row, ids[row]].float()
            assert (got - want[row]).abs().max() < 0.01 * SCALE / TOP_K
            assert host[row, :EXPERTS].count_nonzero() == TOP_K

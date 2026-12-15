"""Check fused softcaps inside TTNN's compacted prefill expert program."""

from collections.abc import Iterator

import pytest
import torch
import ttnn

from tt_models.common.ops.feed_forward import FeedForwardOp, down_blocks, gate_up_units
from tt_models.common.ops.placement import Placement
from tt_models.common.ops.routed_experts import routed_experts


@pytest.fixture(scope="module")
def expert_mesh() -> Iterator[ttnn.MeshDevice]:
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        yield mesh
    finally:
        ttnn.close_mesh_device(mesh)


@pytest.mark.device
@pytest.mark.parametrize("dtype", ["bfloat4_b", "bfloat8_b"])
@pytest.mark.parametrize(
    "geometry",
    [(4, 2, 96, 128, 64), (1, 1, 32, 2304, 576)],
    ids=["compacted", "full-width"],
)
def test_compacted_inkling_experts(
    expert_mesh: ttnn.MeshDevice, dtype: str, geometry: tuple[int, int, int, int, int]
) -> None:
    weight_dtype = getattr(ttnn, dtype)
    rng = torch.Generator().manual_seed(29)
    place = Placement(expert_mesh)
    experts, top_k, tokens, hidden, intermediate = geometry
    op = FeedForwardOp(
        place,
        hidden,
        intermediate,
        experts,
        weight_dtype,
        ttnn.MathFidelity.HiFi3,
        compact_down=True,
    )
    x = torch.randn(tokens, hidden, generator=rng).bfloat16()
    # Choose values exactly representable in both packed formats so this
    # test catches activation/routing errors rather than quantization loss.
    levels = torch.tensor([-4, -2, -1, 0, 1, 2, 4], dtype=torch.bfloat16) / 16
    gate, up, down = (
        levels[torch.randint(len(levels), shape, generator=rng)]
        for shape in (
            (experts, intermediate, hidden),
            (experts, intermediate, hidden),
            (experts, hidden, intermediate),
        )
    )
    rows = torch.arange(tokens)
    ids = (
        torch.stack([(rows + i) % experts for i in range(top_k)], dim=1)
        .sort(dim=1)
        .values
    )
    weight = (torch.rand(tokens, top_k, generator=rng) + 0.2).bfloat16()
    # The router layout encodes expert ids as uint16 beside BF16 weights.
    raw = torch.cat((ids.to(torch.uint16), weight.view(torch.uint16)), dim=1)
    routes = raw.view(torch.bfloat16).reshape(1, 1, tokens // 32, 32 * 2 * top_k)

    def upload(
        value: torch.Tensor,
        dt: ttnn.DataType = ttnn.bfloat16,
        layout: ttnn.Layout = ttnn.TILE_LAYOUT,
        mem: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
    ) -> ttnn.Tensor:
        return ttnn.from_torch(
            value, dtype=dt, layout=layout, device=expert_mesh, memory_config=mem
        )

    got = routed_experts(
        op,
        upload(x[None, None]),
        upload(routes, layout=ttnn.ROW_MAJOR_LAYOUT),
        upload(
            gate_up_units(torch.cat((gate, up), dim=1), 1),
            weight_dtype,
            mem=place.shard_memory_config(op.gu_tiles),
        ),
        upload(
            down_blocks(down, 1, op.down_stride),
            weight_dtype,
            mem=place.shard_memory_config(op.d_tiles),
        ),
        top_k,
        inkling_swiglu=True,
    )
    raw_gate = torch.einsum("ih,ejh->iej", x.float(), gate.float())
    raw_up = torch.einsum("ih,ejh->iej", x.float(), up.float())
    act = (
        4
        * torch.tanh(raw_gate / 4)
        * torch.sigmoid(raw_gate)
        * (25 * torch.tanh(raw_up / 25))
    )
    selected = (act[rows[:, None], ids] * weight[..., None]).bfloat16().float()
    partials = torch.einsum("isj,ishj->ish", selected, down[ids].float()).bfloat16()
    expected = partials.float().sum(dim=1).bfloat16().float()
    out = ttnn.to_torch(got)[0, 0].float()
    assert torch.isfinite(out).all()
    assert (
        torch.linalg.vector_norm(out - expected) / torch.linalg.vector_norm(expected)
        < 0.01
    )

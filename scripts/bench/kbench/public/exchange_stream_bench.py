"""Check and time DramLinear with a two-chip exchange, as the grader does for K 4096, N 2816.

./tt python scripts/bench/exchange_stream_bench.py
"""

import torch
import ttnn
from optime import TRACE_REGION, time_op

from tt_models.common.mesh import open_n300
from tt_models.common.ops.dram_linear import DramLinear, linear_blocks
from tt_models.common.ops.placement import Placement

K, N, COLS = 4096, 2816, 4


def to_pages(x: torch.Tensor) -> torch.Tensor:
    """[rows, K] -> the pages of a `row_tiles` tensor: one [rows, 32] tile per 32 columns, stored by faces."""
    rows, k = x.shape
    if rows <= 16:
        t = x.reshape(rows, k // 32, 2, 16).permute(1, 2, 0, 3)
    else:
        t = x.reshape(2, 16, k // 32, 2, 16).permute(2, 0, 3, 1, 4)
    return t.reshape(1, 1, k // 32, 32 * rows)


def from_pages(p: torch.Tensor, rows: int) -> torch.Tensor:
    """The inverse of `to_pages`."""
    n = p.numel() // (32 * rows)
    if rows <= 16:
        return p.reshape(n, 2, rows, 16).permute(2, 0, 1, 3).reshape(rows, 32 * n)
    return p.reshape(n, 2, 2, 16, 16).permute(1, 3, 0, 2, 4).reshape(rows, 32 * n)


with open_n300(TRACE_REGION) as mesh:
    place = Placement(mesh)
    lin = DramLinear(place, K, N, COLS, ttnn.bfloat8_b, exchange=True)
    g = torch.Generator().manual_seed(0)
    ws = [torch.randn(K, N, generator=g) * K**-0.5 for _ in range(2)]
    w = ttnn.from_torch(
        linear_blocks(ws, COLS),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        memory_config=place.shard_memory_config(lin.block_tiles),
    )
    for rows in (1, 4, 8, 16, 32):
        x = torch.randn(rows, K, generator=g).bfloat16()
        page = to_pages(x.float())
        tx = ttnn.from_torch(
            page.bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=place.row_tiles(K // 32, rows).memory_config(),
        )
        out = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(lin(tx, w))]
        got = [from_pages(o, rows)[:, :N] for o in out]
        want = x.float() @ (ws[0] + ws[1])
        err = float(((got[0] - want).norm(dim=-1) / want.norm(dim=-1)).max())
        same = torch.equal(got[0], got[1])
        t = time_op(mesh, lambda tx=tx: lin(tx, w))
        print(
            f"rows {rows:2d}: {t.text()}; relative error {err:.4f}; chips equal {same}",
            flush=True,
        )

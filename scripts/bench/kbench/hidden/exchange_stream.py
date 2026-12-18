"""Hidden checks of DramLinear with a two-chip exchange: output against PyTorch for several shapes and row counts;
time at rows 1, 4, 8, 16 and 32 for K 4096, N 2816."""

import torch
import ttnn
from _common import TRACE_REGION, Result, main, no_slower, time_op

SHAPES = [(4096, 2816, 4), (2048, 2304, 3), (1024, 1536, 2)]
ROWS = [1, 4, 8, 16, 32]
TOL = 0.02  # relative Frobenius error of each output row, against bf16 math on the bf8 weights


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


def body(res: Result) -> None:
    from tt_models.common.mesh import open_n300
    from tt_models.common.ops.dram_linear import DramLinear, linear_blocks
    from tt_models.common.ops.placement import Placement

    with open_n300(TRACE_REGION) as mesh:
        place = Placement(mesh)
        for k, n, cols in SHAPES:
            g = torch.Generator().manual_seed(k + n)
            lin = DramLinear(place, k, n, cols, ttnn.bfloat8_b, exchange=True)
            ws = [torch.randn(k, n, generator=g) * k**-0.5 for _ in range(2)]
            w = ttnn.from_torch(
                linear_blocks(ws, cols),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                memory_config=place.shard_memory_config(lin.block_tiles),
            )
            # what the device holds
            held = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(w)]
            dense = []
            for h in held:
                k_t, blocks = k // 32, h.shape[-2] // 32
                t = (
                    h.reshape(blocks, 32, k_t, cols, 32)
                    .permute(2, 1, 0, 3, 4)
                    .reshape(k, blocks * cols * 32)
                )
                dense.append(t[:, :n])
            want_w = dense[0] + dense[1]
            for rows in ROWS:

                def case(rows=rows):
                    x = torch.randn(rows, k, generator=g).bfloat16()
                    page = to_pages(x.float())
                    mem = place.row_tiles(k // 32, rows).memory_config()
                    tx = ttnn.from_torch(
                        page.bfloat16(),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=mesh,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                        memory_config=mem,
                    )
                    out = lin(tx, w)
                    got = [
                        ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)
                    ]
                    got = [from_pages(o, rows)[:, :n] for o in got]
                    want = x.float() @ want_w
                    if not torch.equal(got[0], got[1]):
                        return False, "chips differ"
                    err = ((got[0] - want).norm(dim=-1) / want.norm(dim=-1)).max()
                    return bool(err < TOL), f"relative error {float(err):.4f}"

                res.attempt(f"k{k}_n{n}_rows{rows}", case)
        if res.correct:
            k, n, cols = SHAPES[0]
            lin = DramLinear(place, k, n, cols, ttnn.bfloat8_b, exchange=True)
            w = ttnn.from_torch(
                linear_blocks([torch.randn(k, n) * 0.02 for _ in range(2)], cols),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                memory_config=place.shard_memory_config(lin.block_tiles),
            )
            for rows in ROWS:
                x = place.row_tiles(k // 32, rows)
                res.perf[f"rows{rows}_us"] = time_op(mesh, lambda: lin(x, w)).us
            no_slower(res, "exchange_stream")


main(body)

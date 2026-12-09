"""Page gather: a tensor whose tiles are the tiles of another one in a different order.

The decode programs store their weights and states in layouts of their own (`linear_blocks`,
`router_shards`, the hyper-connection blocks, per-head pages). Prefill runs TTNN matmuls, which need
plain [K, N] matrices, so it gathers the tiles of a layer's weights into a temporary plain copy
instead of keeping a second copy of every weight. Every layout here is a permutation of tiles, so
one index table serves all the layers.
"""

from pathlib import Path

import torch
import ttnn

from tt_models.models.gemma4.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    core_set,
    grid_cores,
    source,
)
from tt_models.models.gemma4.ops.program import kernel as _kernel

KERNELS = Path(__file__).with_name("kernels")
TILE = 32
BATCH = 4  # pages per read barrier


def kernel(*args, **kwargs):
    return _kernel(source(KERNELS, "gather_pages.cpp"), *args, **kwargs)


class PageGather:
    """Copies page src[i] of a source tensor to page dst[i] of the output, for every i.

    shape: the output shape when the gather allocates it (a TILE tensor of the source's dtype).
    """

    def __init__(
        self, mesh, src: torch.Tensor, dst: torch.Tensor | None = None, shape=None
    ):
        self.mesh = mesh
        self.count = src.numel()
        dst = torch.arange(self.count) if dst is None else dst
        table = torch.cat([src.reshape(-1), dst.reshape(-1)]).to(torch.int32)
        self.index = ttnn.from_torch(
            table.reshape(1, 1, 1, -1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.shape = shape

    def __call__(self, src: ttnn.Tensor, out: ttnn.Tensor | None = None) -> ttnn.Tensor:
        if out is None:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape(self.shape),
                src.dtype,
                ttnn.TILE_LAYOUT,
                self.mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
        page = TILE_BYTES[src.dtype]
        cores = grid_cores(self.mesh)
        per = -(-self.count // len(cores))
        cores = cores[: -(-self.count // per)]
        where = core_set(cores)
        index_bytes = 8 * self.count
        cbs = [
            cb(0, 2 * BATCH, src.dtype, where),
            cb(1, 1, ttnn.uint32, where, page_size=4 * per + 64),
            cb(2, 1, ttnn.uint32, where, page_size=4 * per + 64),
        ]
        ranges = [(i * per, min(per, self.count - i * per)) for i in range(len(cores))]
        ct = [page, BATCH]
        kernels = [
            kernel(
                where,
                ttnn.ReaderConfigDescriptor(),
                ct + accessor_args(src, self.index),
                {
                    c: [
                        src.buffer_address(),
                        self.index.buffer_address(),
                        index_bytes,
                        f,
                        n,
                    ]
                    for c, (f, n) in zip(cores, ranges)
                },
                [("READER", "1")],
            ),
            kernel(
                where,
                ttnn.WriterConfigDescriptor(),
                ct + accessor_args(out, self.index),
                {
                    c: [
                        out.buffer_address(),
                        self.index.buffer_address(),
                        index_bytes,
                        f,
                        n,
                    ]
                    for c, (f, n) in zip(cores, ranges)
                },
                [("DST_OFFSET", str(self.count))],
            ),
        ]
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        return ttnn.generic_op([src, self.index, out], program)


def plain_linear(k: int, n: int, cols: int) -> torch.Tensor:
    """Source pages of the plain [K, N] matrix (N padded to whole blocks) in `linear_blocks`."""
    k_t, n_t = k // TILE, -(-n // TILE)
    n_t = -(-n_t // cols) * cols
    kk = torch.arange(k_t)[:, None]
    nn = torch.arange(n_t)[None, :]
    return (nn // cols) * (k_t * cols) + kk * cols + nn % cols


def plain_router(k: int, experts: int) -> torch.Tensor:
    """Source pages of the plain [K, E] router matrix in `router_shards`."""
    k_t, cols = k // TILE, experts // TILE
    return torch.arange(cols)[None, :] * k_t + torch.arange(k_t)[:, None]

"""RMSNorms of one tile row of tokens, fused with the neighbouring residual add and scalar.

    outs[o] = (norm(x) * gammas[o] [+ norm(x2) * gamma2] [+ residual]) * scalar

The kernels come from the Gemma 4 demo of tt-metal (Apache-2.0, see their headers).
"""

import struct

import torch
import ttnn

from tt_models.common.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
    kernel,
)

TILE = 32


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def gamma_tile_row(w: torch.Tensor) -> torch.Tensor:
    """[W] -> [1, 1, 32, W]: the norm weight replicated on every row of a tile row."""
    return w.float().reshape(1, 1, 1, -1).expand(1, 1, TILE, -1).contiguous()


def fused_norm(
    x: ttnn.Tensor,
    gammas: list[ttnn.Tensor | None],
    eps: float,
    x2: ttnn.Tensor | None = None,
    gamma2: ttnn.Tensor | None = None,
    residual: ttnn.Tensor | None = None,
    scalar: float = 1.0,
    memory_config: ttnn.MemoryConfig = ttnn.L1_MEMORY_CONFIG,
):
    """x [1, 1, T <= 32, W] bf16 TILE interleaved; gammas: list of [1, 1, 32, W] tensors or None."""
    device = x.device()
    width = x.shape[3]
    cols_t = width // TILE
    nout, nin = len(gammas), 1 if x2 is None else 2
    gamma_list = [gammas[0], gamma2] if nin == 2 else list(gammas)
    gmask = sum(1 << i for i, g in enumerate(gamma_list) if g is not None)
    # The exchange is all-to-all, so use the fewest cores whose tiles fit one fp32 dest window.
    per = next(p for p in range(8 // nin, 0, -1) if cols_t % p == 0)
    n = cols_t // per
    recv_t = -(-n // TILE)
    outs = [
        ttnn.allocate_tensor_on_device(
            x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config
        )
        for _ in gammas
    ]
    cores = grid_cores(device, n)
    where = core_set(cores)
    noc = [device.worker_core_from_logical_core(c) for c in cores]
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    block = nin * 128
    cbs = [
        cb(0, per, bf16, where),
        cb(1, per if nin == 2 else 1, bf16, where),
        cb(2, per, bf16, where),
        cb(3, per, bf16, where),
        cb(4, per, bf16, where),
        cb(5, per if residual is not None else 1, bf16, where),
        cb(6, 1, bf16, where),
        cb(7, per, f32, where),
        cb(8, nin, f32, where),
        cb(9, nin * recv_t, f32, where),
        cb(10, nin, f32, where),
        cb(11, 1, f32, where, n * block),
        cb(12, 1, f32, where, block),
        cb(16, per, bf16, where),
        cb(17, per if nout > 1 else 1, bf16, where),
        cb(18, per if nout > 2 else 1, bf16, where),
    ]
    x1 = x if x2 is None else x2
    g = [x if t is None else t for t in (gamma_list + [None] * 3)[:3]]
    res = x if residual is None else residual
    o = (outs + [outs[0]] * 2)[:3]
    common = [per, n, recv_t, nin, nout, int(residual is not None), gmask]
    reader_ct = [0, 1, 2, 3, 4, 5, 6, 9, 11] + common + [0]
    reader_ct += accessor_args(x, x1, *g, res)
    writer_ct = [8, 12, 11, 16, 17, 18, per, n, nin, nout, 0] + accessor_args(*o)
    compute_ct = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17, 18] + common
    compute_rt = [f32_bits(eps), f32_bits(1.0 / width)] + [f32_bits(scalar)] * 3
    coords = [v for c in noc for v in (c.x, c.y)]
    addr = [t.buffer_address() for t in (x, x1, *g, res)]
    out_addr = [t.buffer_address() for t in o]
    reader_rt = {c: addr + [i * per, i * per] for i, c in enumerate(cores)}
    writer_rt = {c: out_addr + [i * per, i] + coords for i, c in enumerate(cores)}
    kernels = [
        kernel(
            "reader_fused_norm_decode.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            reader_ct,
            reader_rt,
        ),
        kernel(
            "writer_fused_norm_decode.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            writer_ct,
            writer_rt,
        ),
        kernel(
            "compute_fused_norm_decode.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
            compute_ct,
            dict.fromkeys(cores, compute_rt),
        ),
    ]
    sems = [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, where, 0)]
    io = [t for t in (x, x2, *gamma_list, residual) if t is not None] + outs
    ttnn.generic_op(
        io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    )
    return outs

"""RMSNorm of one tile row of tokens.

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


def rms_norm(
    x: ttnn.Tensor,
    gamma: ttnn.Tensor,
    eps: float,
    memory: ttnn.MemoryConfig = ttnn.L1_MEMORY_CONFIG,
) -> ttnn.Tensor:
    """Apply the final norm to a bf16 tile tensor [1, 1, T <= 32, W]."""
    device = x.device()
    width = x.shape[3]
    cols_t = width // TILE
    # Use the fewest cores whose tiles fit one fp32 dest window.
    per = next(p for p in range(8, 0, -1) if cols_t % p == 0)
    n = cols_t // per
    recv_t = -(-n // TILE)
    out = ttnn.allocate_tensor_on_device(
        x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory
    )
    cores = grid_cores(device, n)
    where = core_set(cores)
    noc = [device.worker_core_from_logical_core(c) for c in cores]
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    block = TILE * 4  # one fp32 sum per row
    cbs = [
        cb(0, per, bf16, where),
        cb(2, per, bf16, where),
        cb(6, 1, bf16, where),
        cb(7, per, f32, where),
        cb(8, 1, f32, where),
        cb(9, recv_t, f32, where),
        cb(10, 1, f32, where),
        cb(11, 1, f32, where, n * block),
        cb(12, 1, f32, where, block),
        cb(16, per, bf16, where),
    ]
    reader_ct = [per, n, recv_t] + accessor_args(x, gamma)
    writer_ct = [per, n] + accessor_args(out)
    compute_ct = [per, recv_t]
    compute_rt = [f32_bits(eps), f32_bits(1.0 / width)]
    coords = [v for c in noc for v in (c.x, c.y)]
    addr = [x.buffer_address(), gamma.buffer_address()]
    reader_rt = {c: addr + [i * per] for i, c in enumerate(cores)}
    writer_rt = {c: [out.buffer_address(), i] + coords for i, c in enumerate(cores)}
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
            compute_config(ttnn.MathFidelity.HiFi3, full_sync=True),
            compute_ct,
            dict.fromkeys(cores, compute_rt),
        ),
    ]
    sems = [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, where, 0)]
    ttnn.generic_op(
        [x, gamma, out],
        ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
    )
    return out

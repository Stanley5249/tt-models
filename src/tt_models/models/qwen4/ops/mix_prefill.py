"""Prefill programs of the hyper-connection mix, around two TTNN matmuls (see `HyperMix.prefill`).

`mix_norm` reads every stream of x once: with an injection it adds y * w_s, writes the residual,
and writes xn = x * gamma_s / S * rsqrt(mean(x^2) + eps) with the streams side by side as
[1, 1, T, S * H]. The down projection is then one matmul over K = S * H, and the up projection
writes u in the same layout. `mix_gate` sums sigmoid(u_s) * xn_s over the streams.

Each elementwise step of the plain TTNN mix moved a whole [1, S, T, H] tensor through DRAM; these
two programs move each one once.
"""

import torch
import ttnn

from tt_models.common.ops.norm import f32_bits
from tt_models.common.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
)
from tt_models.models.qwen4.ops import kernel

TILE = 32
CH = 8  # tiles per chunk of mix_norm
CJ = 8  # column tiles per unit of mix_gate


def selector(mesh: ttnn.MeshDevice) -> ttnn.Tensor:
    """One tile with ones in column 0: a matmul with it sums the rows of a tile."""
    sel = torch.zeros(1, 1, TILE, TILE)
    sel[..., 0] = 1.0
    return ttnn.from_torch(
        sel,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _split(
    units: int, cores: list[ttnn.CoreCoord]
) -> list[tuple[ttnn.CoreCoord, int, int]]:
    """Contiguous runs of units: [(core, first, count)] over at most all the cores."""
    per = -(-units // len(cores))
    return [
        (c, i * per, min(per, units - i * per))
        for i, c in enumerate(cores)
        if i * per < units
    ]


def mix_norm(
    x: ttnn.Tensor,
    gamma: ttnn.Tensor,
    sel: ttnn.Tensor,
    eps: float,
    y: ttnn.Tensor | None = None,
    w: ttnn.Tensor | None = None,
    *,
    ch: int = CH,
):
    """x [1, S, T, H] bf16 TILE; gamma [1, S, 1, H] TILE (gamma / S); y [1, 1, T, H] and
    w [1, S, T, 1] for the injection; ch: tiles per chunk, which divides H / 32. Returns (xn [1, 1, T, S * H], the residual: x2 or x)."""
    mesh = x.device()
    _, S, T, H = x.shape
    h_t, rt = H // TILE, x.padded_shape[2] // TILE
    assert h_t % ch == 0
    inject = y is not None
    dram = ttnn.DRAM_MEMORY_CONFIG
    xn = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, S * H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram
    )
    x2 = (
        ttnn.allocate_tensor_on_device(
            x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram
        )
        if inject
        else x
    )
    y = x if y is None else y
    w = x if w is None else w
    runs = _split(S * rt, grid_cores(mesh))
    where = core_set([c for c, _, _ in runs])
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [
        cb(0, 2 * ch, bf16, where),
        cb(1, 2 * ch, bf16, where),
        cb(2, 2, bf16, where),
        cb(3, 2 * ch, bf16, where),
        cb(4, 1, bf16, where),
        cb(5, h_t, bf16, where),
        cb(6, 1, f32, where),
        cb(7, 1, f32, where),
        cb(8, ch, f32, where),
        cb(16, 2 * ch, bf16, where),
        cb(17, 2 * ch, bf16, where),
    ]
    head = [int(inject), h_t, rt, ch]
    reader_rt = [x.buffer_address(), y.buffer_address(), w.buffer_address()]
    reader_rt += [gamma.buffer_address(), sel.buffer_address()]
    kernels = [
        kernel(
            "mix_norm_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            head + accessor_args(x, y, w, gamma, sel),
            {c: reader_rt + [first, n] for c, first, n in runs},
        ),
        kernel(
            "mix_norm_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            head + [S] + accessor_args(x2, xn),
            {
                c: [x2.buffer_address(), xn.buffer_address(), first, n]
                for c, first, n in runs
            },
        ),
        kernel(
            "mix_norm_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
            head,
            {c: [n, f32_bits(eps), f32_bits(1.0 / H)] for c, _, n in runs},
        ),
    ]
    io = [x, gamma, sel] + ([y, w, x2] if inject else []) + [xn]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return xn, x2


def mix_gate(u: ttnn.Tensor, xn: ttnn.Tensor, streams: int):
    """u and xn [1, 1, T, S * H] bf16 TILE -> sum_s sigmoid(u_s) * xn_s as [1, 1, T, H]."""
    mesh = u.device()
    T, width = u.shape[2], u.shape[3]
    H = width // streams
    h_t, rt = H // TILE, u.padded_shape[2] // TILE
    assert h_t % CJ == 0
    assert 8 % streams == 0
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, H]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    runs = _split(rt * h_t // CJ, grid_cores(mesh))
    where = core_set([c for c, _, _ in runs])
    bf16 = ttnn.bfloat16
    cbs = [
        cb(0, 2 * streams * CJ, bf16, where),
        cb(1, 2 * streams * CJ, bf16, where),
        cb(16, 2 * CJ, bf16, where),
    ]
    head = [h_t, streams, CJ]
    kernels = [
        kernel(
            "mix_gate_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            head + accessor_args(u, xn),
            {
                c: [u.buffer_address(), xn.buffer_address(), first, n]
                for c, first, n in runs
            },
        ),
        kernel(
            "mix_gate_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            head + accessor_args(out),
            {c: [out.buffer_address(), first, n] for c, first, n in runs},
        ),
        kernel(
            "mix_gate_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
            head,
            {c: [n] for c, _, n in runs},
        ),
    ]
    ttnn.generic_op(
        [u, xn, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    )
    return out

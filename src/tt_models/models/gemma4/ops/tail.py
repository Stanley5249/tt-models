"""Host side of the norm rounds that end a streaming decode program (see kernels/tail.hpp)."""

from dataclasses import dataclass, field

import ttnn

from tt_models.models.gemma4.ops.norm import f32_bits
from tt_models.models.gemma4.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    kernel,
)

ATTENTION, MLP, EXPERTS, START = 1, 2, 3, 4
CB_SQ, CB_INV, CB_Z, CB_G, CB_RES, CB_Y = 14, 15, 17, 18, 19, 20
CB_SQIN, CB_SUM, CB_ONES, CB_INVOUT = 21, 22, 23, 24
SEM_SQ, SEM_INV = 8, 9
OUTPUTS = {ATTENTION: 4, MLP: 1, EXPERTS: 2, START: 1}


@dataclass
class Tail:
    """What follows the exchanged projection output y of a decode program.

    ATTENTION  z = residual + norm(y) g0;  outputs z, norm(z) g1, norm(z) g2, norm(z)
    MLP        outputs norm(y) g0
    START      outputs norm(y) g0, for y already in CB_Z
    EXPERTS    t = norm(y) g0 + mlp;  z = (residual + norm(t) g1) * scalar;  outputs z, norm(z) g2

    gammas are [1, 1, 32, W] tile tensors with the norm weight on every row; residuals and outputs
    are `row_tiles` tensors.
    """

    kind: int
    eps: float
    gammas: list
    residuals: list = field(default_factory=list)
    scalar: float = 1.0

    def allocate(self, place, cols: int, rows: int) -> list:
        return [place.row_tiles(cols, rows) for _ in range(OUTPUTS[self.kind])]

    def io(self) -> list:
        return self.gammas + self.residuals

    def defines(self) -> list:
        return [("TAIL", str(self.kind))]

    def buffers(self, place, workers: int, cols: int, rows: int) -> list:
        e = place.everywhere
        f32, bf16 = ttnn.float32, ttnn.bfloat16

        def tiles(index, pages, fmt):
            return cb(index, pages, fmt, e, rows=rows)

        out = [
            tiles(CB_INV, 1, f32),
            tiles(CB_SQIN, workers, f32),
            tiles(CB_SQ, 1, f32),
            tiles(CB_Z, cols, bf16),
            tiles(CB_G, len(self.gammas) * cols, bf16),
            tiles(CB_Y, cols, f32),
            tiles(CB_SUM, 1, f32),
            cb(CB_ONES, 1, bf16, e),
            tiles(CB_INVOUT, 1, f32),
        ]
        if self.residuals:
            out.append(tiles(CB_RES, len(self.residuals) * cols, bf16))
        return out

    def semaphores(self, place) -> list:
        return [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, place.everywhere, 0)
            for i in (SEM_SQ, SEM_INV)
        ]

    def accessors(self, out) -> list[int]:
        residual = self.residuals[0] if self.residuals else out
        return accessor_args(self.gammas[0], residual, out)

    def writer_args(self, outs) -> list[int]:
        return [t.buffer_address() for t in self.io() + outs]

    def hub_kernel(self, hub, workers: int, width: int, rows: int):
        return kernel(
            "tail_hub_compute.cpp",
            core_set([hub]),
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
            [workers],
            {hub: [f32_bits(self.eps), f32_bits(1.0 / width)]},
            self.defines() + [("TILE_H", str(rows))],
        )

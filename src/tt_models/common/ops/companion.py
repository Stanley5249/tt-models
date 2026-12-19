"""A program part that computes the input of a streaming program next to it.

A program that streams weights from DRAM waits for its input first, and the DRAM is idle until then. When the cores that
compute the input belong to the same program, the weights arrive meanwhile.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import ttnn

from tt_models.common.ops.program import cb

if TYPE_CHECKING:
    from tt_models.common.ops.placement import Placement

CB_KEPT = 24  # a buffer index that no companion uses


class Companion(Protocol):
    """The part. Its cores are not those of the program."""

    outs: list[ttnn.Tensor]

    def io(self) -> list[ttnn.Tensor]:
        """The tensors that it reads."""
        ...

    def cores(self, chip: int) -> ttnn.CoreRangeSet:
        """Where it runs."""
        ...

    def sends(self) -> int:
        """How often it increments the semaphore of `kernels`."""
        ...

    def buffers(self, chip: int) -> list[ttnn.CBDescriptor]:
        """Its circular buffers."""
        ...

    def semaphores(self, chip: int) -> list[ttnn.SemaphoreDescriptor]:
        """Its semaphores."""
        ...

    def kernels(
        self, chip: int, signal: tuple[int, list[ttnn.CoreCoord]]
    ) -> list[ttnn.KernelDescriptor]:
        """Its kernels. signal: the semaphore to increment on some cores when a part of `outs` is written."""
        ...


def kept(
    place: Placement, cores: ttnn.CoreRangeSet, size: int
) -> list[ttnn.CBDescriptor]:
    """Keep `size` bytes free at the start of the buffers of a companion's cores.

    The hub multicasts over all decode cores, so it writes there too. Only cores with kernels may have a buffer:
    tt-metal sizes its table of buffers by the kernels, and writes beyond its end for a higher index elsewhere.
    """
    last = place.grid.x - 1
    inside = [
        ttnn.CoreRange(r.start, ttnn.CoreCoord(min(r.end.x, last), r.end.y))
        for r in cores.ranges()
        if r.start.x <= last
    ]
    if not inside:
        return []
    where = ttnn.CoreRangeSet(inside)
    return [cb(CB_KEPT, 1, ttnn.uint32, where, page_size=size)]

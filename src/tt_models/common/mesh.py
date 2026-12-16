"""Open and close the N300 1x2 mesh with the fabric that the all-reduce needs."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import ttnn

if TYPE_CHECKING:
    from collections.abc import Generator

    from vllm_tenstorrent.model import MeshSpec

# L1 for kernel binaries and arguments, as `worker_l1_size` leaves it under vLLM.
# With the default of 69 KB the Gemma 4 decode programs evict each other, and the
# device idles while the dispatcher sends them again.
KERNEL_CONFIG = 172 * 1024
GUESS_KERNEL_CONFIG = 202 * 1024  # for decode with guessed experts, one user


def n300_spec(trace_region_size: int, kernel_config: int = KERNEL_CONFIG) -> MeshSpec:
    """Use the same fabric and worker memory budget for both serving models."""
    from vllm_tenstorrent.model import MeshSpec

    return MeshSpec(
        shape=(1, 2),
        fabric="FABRIC_1D",
        trace_region_size=trace_region_size,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - kernel_config,
    )


@contextlib.contextmanager
def open_n300(
    trace_region_size: int = 0, kernel_config: int = KERNEL_CONFIG
) -> Generator[ttnn.MeshDevice]:
    """Open the serving mesh outside vLLM, for tests and scripts."""
    from vllm_tenstorrent import device

    spec = n300_spec(trace_region_size, kernel_config)
    mesh = device.open_mesh(spec)
    try:
        yield mesh
    finally:
        device.close_mesh(mesh, spec)

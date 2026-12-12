"""Open and close the N300 1x2 mesh with the fabric that the all-reduce needs."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import ttnn

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from vllm_tenstorrent.model import MeshSpec

_PER_MESH: list[Callable[[], None]] = []

# L1 for kernel binaries and arguments, as `worker_l1_size` leaves it under vLLM.
# With the default of 69 KB the Gemma 4 decode programs evict each other, and the
# device idles while the dispatcher sends them again.
KERNEL_CONFIG = 172 * 1024


def per_mesh_cache[K, V]() -> dict[K, V]:
    """A module-level cache of mesh-bound objects, keyed by id(mesh).

    open_n300 clears every such cache when it closes its mesh, because a later
    mesh can reuse the closed one's id while the cached objects still point at
    the old device. (Under vLLM the plugin owns one mesh per process.)
    """
    cache: dict[K, V] = {}
    _PER_MESH.append(cache.clear)
    return cache


def n300_spec(trace_region_size: int) -> MeshSpec:
    """Use the same fabric and worker memory budget for both serving models."""
    from vllm_tenstorrent.model import MeshSpec

    return MeshSpec(
        shape=(1, 2),
        fabric="FABRIC_1D",
        trace_region_size=trace_region_size,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - KERNEL_CONFIG,
    )


@contextlib.contextmanager
def open_n300(trace_region_size: int = 0) -> Generator[ttnn.MeshDevice]:
    """Open a mesh using the configured topology."""
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 2),
        trace_region_size=trace_region_size,
        num_command_queues=1,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - KERNEL_CONFIG,
    )
    try:
        yield mesh
    finally:
        for clear in _PER_MESH:
            clear()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

"""Small helpers to assemble `ttnn.generic_op` programs."""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import ttnn

type RuntimeArgs = Mapping[ttnn.CoreCoord, Sequence[int]]
type KernelConfig = (
    ttnn.ReaderConfigDescriptor
    | ttnn.WriterConfigDescriptor
    | ttnn.DataMovementConfigDescriptor
    | ttnn.ComputeConfigDescriptor
)

KERNELS = Path(__file__).resolve().parent / "kernels"
TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.float32: 4096,
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat4_b: 576,
}


@functools.cache
def source(directory: Path, name: str) -> str:
    """The path of a kernel source: a prefill pass names a few thousand, and `Path` is slow."""
    return str(directory / name)


def core_set(cores: Iterable[ttnn.CoreCoord]) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def grid_cores(device: ttnn.MeshDevice, n: int | None = None) -> list[ttnn.CoreCoord]:
    """The first `n` worker cores in row-major order (all of them by default)."""
    g = device.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
    return cores[:n]


def tile_bytes(fmt: ttnn.DataType, rows: int = 32) -> int:
    return TILE_BYTES[fmt] if rows == 32 else TILE_BYTES[fmt] * rows // 32


def cb(
    index: int,
    pages: int,
    fmt: ttnn.DataType,
    cores: ttnn.CoreRangeSet,
    page_size: int | None = None,
    rows: int = 32,
) -> ttnn.CBDescriptor:
    """A circular buffer of `pages` tiles of `rows` rows (or pages of `page_size` bytes)."""
    page = page_size or tile_bytes(fmt, rows)
    descriptor = ttnn.CBFormatDescriptor(
        buffer_index=index, data_format=fmt, page_size=page
    )
    if rows != 32 and page_size is None:
        descriptor.tile = ttnn.TileDescriptor(ttnn.Tile((rows, 32)))
    return ttnn.CBDescriptor(
        total_size=pages * page, core_ranges=cores, format_descriptors=[descriptor]
    )


def row_tiles(
    device: ttnn.MeshDevice,
    cols: int,
    rows: int,
    dtype: ttnn.DataType = ttnn.bfloat16,
    memory_config: ttnn.MemoryConfig = ttnn.L1_MEMORY_CONFIG,
) -> ttnn.Tensor:
    """A decode tensor of `rows` tokens: one page per column tile, holding a [rows, 32] tile.

    Tiles only as high as the batch keep the multicasts, exchanges and the math of a decode
    step proportional to the live tokens. ttnn sees a row-major tensor [1, 1, cols, 32 * rows].
    """
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, cols, 32 * rows]),
        dtype,
        ttnn.ROW_MAJOR_LAYOUT,
        device,
        memory_config,
    )


def on_hub(x: ttnn.Tensor) -> list[tuple[str, str]]:
    """Kernel defines for an input that may be a `Placement.row_tiles` tensor."""
    return [("X_ON_HUB", "1")] if x.memory_config().is_sharded() else []


def tile_rows(x: ttnn.Tensor) -> int:
    """Rows per tile of a tile tensor or of a `row_tiles` tensor."""
    return 32 if x.layout == ttnn.TILE_LAYOUT else x.shape[3] // 32


def kernel(
    name: str,
    cores: ttnn.CoreRangeSet,
    config: KernelConfig,
    ct: Sequence[int] = (),
    rt: RuntimeArgs | None = None,
    defines: Sequence[tuple[str, str]] = (),
    *,
    directory: Path = KERNELS,
) -> ttnn.KernelDescriptor:
    """`rt`: {CoreCoord: [args]} or None."""
    args = ttnn.RuntimeArgs()
    for core, values in (rt or {}).items():
        args[core.x][core.y] = list(values)
    return ttnn.KernelDescriptor(
        kernel_source=source(directory, name),
        core_ranges=cores,
        compile_time_args=list(ct),
        runtime_args=args,
        defines=list(defines),
        config=config,
    )


def compute_config(
    fidelity: ttnn.MathFidelity,
    fp32: bool = True,
    full_sync: bool = False,
    approx: bool = False,
    fp32_cbs: Sequence[int] = (),
) -> ttnn.ComputeConfigDescriptor:
    """`fp32_cbs`: buffers whose tiles are unpacked straight into dest with all 32 bits.

    With `fp32`, use at most HiFi3 (see common.HIFI3).
    """
    modes = [ttnn.UnpackToDestMode.Default] * 64  # one per buffer index
    for i in fp32_cbs:
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity,
        fp32_dest_acc_en=fp32,
        dst_full_sync_en=full_sync,
        math_approx_mode=approx,
    )
    if fp32_cbs:
        config.unpack_to_dest_mode = modes
    return config


def accessor_args(*tensors: ttnn.Tensor) -> list[int]:
    out: list[int] = []
    for t in tensors:
        out += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    return out


def reader_config(noc: int) -> ttnn.DataMovementConfigDescriptor:
    """Data movement on NCRISC over the given NoC (the writer then uses the other one)."""
    return ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0,
    )


def writer_config(noc: int) -> ttnn.DataMovementConfigDescriptor:
    """Data movement on BRISC over the given NoC."""
    return ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0,
        noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0,
    )

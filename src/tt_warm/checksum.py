"""Add up ranges of DRAM on the device, to notice when something wrote to memory that it does not own."""

from pathlib import Path
from typing import Any

import torch
import ttnn

CHUNK = 16384
MOST_RANGES = 150  # that fit the arguments of a kernel
SOURCE = str(Path(__file__).with_name("checksum.cpp"))
RISCS = (ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)

type Range = tuple[int, int]  # address and bytes, the same in every bank


def merge(ranges: list[Range]) -> list[Range]:
    """Join neighbors."""
    out: list[Range] = []
    for start, size in sorted(ranges):
        if out and sum(out[-1]) == start:
            out[-1] = out[-1][0], out[-1][1] + size
        else:
            out.append((start, size))
    return out


def checksum(mesh: Any, ranges: list[Range]) -> int:
    """The sum of all words in these ranges, each times a number for its place, modulo 2^32."""
    joined = merge(ranges)
    parts = [joined[i : i + MOST_RANGES] for i in range(0, len(joined), MOST_RANGES)]
    return sum(_run(mesh, part) for part in parts) % 2**32


def _run(mesh: Any, ranges: list[Range]) -> int:
    grid, banks = mesh.compute_with_storage_grid_size(), mesh.dram_grid_size().x
    per_bank = grid.x * grid.y // banks
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(per_bank * banks)]
    everywhere = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    shard = ttnn.ShardSpec(everywhere, [1, 8], ttnn.ShardOrientation.ROW_MAJOR)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, len(cores), 8]),
        ttnn.uint32,
        ttnn.ROW_MAJOR_LAYOUT,
        mesh,
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard
        ),
    )
    # The number of arguments belongs to a compiled program, so there are only two sizes.
    places = 1 if len(ranges) == 1 else MOST_RANGES
    ranges = ranges + [(0, 0)] * (places - len(ranges))
    kernels: list[Any] = []
    buffers: list[Any] = []
    for risc, processor in enumerate(RISCS):
        args = ttnn.RuntimeArgs()
        for i, core in enumerate(cores):
            share = [i % banks, i // banks * 2 + risc, per_bank * 2]
            args[core.x][core.y] = [
                out.buffer_address() + 4 * risc,
                *share,
                *(n for r in ranges for n in r),
            ]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=SOURCE,
                core_ranges=everywhere,
                compile_time_args=[risc, CHUNK, places],
                runtime_args=args,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=processor, noc=(ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)[risc]
                ),
            )
        )
        form = ttnn.CBFormatDescriptor(risc, ttnn.uint32, CHUNK)
        buffers.append(
            ttnn.CBDescriptor(
                total_size=2 * CHUNK, core_ranges=everywhere, format_descriptors=[form]
            )
        )
    ttnn.generic_op(
        [out, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers)
    )
    sums = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
    out.deallocate(force=True)
    # Words that trade places between banks or chips must change the sum too.
    odd = 2 * torch.arange(len(cores)).remainder(banks) + 1
    odd = odd + 2 * banks * torch.arange(sums.shape[0])[:, None]
    return int((sums[:, 0, :, :2].long() * odd[..., None]).sum() % 2**32)

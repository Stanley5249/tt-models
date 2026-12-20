# ruff: noqa: INP001, T201 -- standalone device diagnostic
"""Repeat the multicasts of the experts under load until they hang.

TT_METAL_OPERATION_TIMEOUT_SECONDS=5 pixi run python stress.py packets|unwaited|shared [--seconds 600]

- packets: every 8 KiB packet and the signal reserve a path, as our hubs did before.
- unwaited: one reservation per transfer, and a second transfer follows at once.
- shared: the same two transfers through multicast.hpp.

After a hang, run `tt-smi -r` while no process uses the card.
"""

import argparse
import time
from pathlib import Path

import ttnn

from tt_models.common.mesh import open_n300
from tt_models.common.ops.placement import Placement, Workers
from tt_models.common.ops.program import (
    cb,
    core_set,
    kernel,
    reader_config,
    writer_config,
)

HERE = Path(__file__).resolve().parent
BYTES = 72 << 10  # 16 rows of 2,304 BF16 values
ROUNDS, PROGRAMS = 4000, 8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["packets", "unwaited", "shared"])
    parser.add_argument("--seconds", type=float, default=600)
    args = parser.parse_args()
    with open_n300(trace_region_size=100 << 20) as mesh:
        place = Placement(mesh)
        weights = ttnn.zeros(
            (1, 1, 2048, 384),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            mesh,
            ttnn.DRAM_MEMORY_CONFIG,
        )

        def build(
            chip: int, workers: Workers, hub: ttnn.CoreCoord
        ) -> ttnn.ProgramDescriptor:
            at = place.noc(hub)
            # 42 workers, as many as the experts of Inkling 2 use
            extra = [(i, i % 2, c) for i, c in enumerate(place.idle[chip][:18])]
            jobs = [
                (q, bank % place.banks, w % 2, core)
                for q, (bank, w, core) in enumerate(workers + extra)
            ]
            kernels = [
                kernel(
                    "hub.cpp",
                    core_set([hub]),
                    writer_config(1),
                    [*place.mcast_args(), BYTES, len(jobs)],
                    {hub: [ROUNDS]},
                    [(args.mode.upper(), "1")],
                    directory=HERE,
                )
            ]
            for noc in (0, 1):
                mine = [(q, bank, core) for q, bank, n, core in jobs if n == noc]
                where = core_set([core for _, _, core in mine])
                worker = {core: [ROUNDS, q, at.x, at.y] for q, _, core in mine}
                reader = {
                    core: [weights.buffer_address(), bank] for _, bank, core in mine
                }
                kernels += [
                    kernel(
                        "worker.cpp",
                        where,
                        writer_config(1 - noc),
                        rt=worker,
                        directory=HERE,
                    ),
                    kernel(
                        "reader.cpp",
                        where,
                        reader_config(noc),
                        rt=reader,
                        directory=HERE,
                    ),
                ]
            buffers = [
                cb(i, 1, ttnn.bfloat16, place.everywhere, size)
                for i, size in enumerate((BYTES, 48 << 10, 8 << 10))
            ]
            return ttnn.ProgramDescriptor(
                kernels=kernels, semaphores=place.semaphores(0, 1, 2), cbs=buffers
            )

        place.run([weights, weights], build)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(PROGRAMS):
            place.run([weights, weights], build)
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        start = last = time.monotonic()
        rounds = 0
        while last - start < args.seconds:
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            rounds += ROUNDS * PROGRAMS
            last = time.monotonic()
            print(f"{rounds} rounds in {last - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()

"""Soak test: many traced decode steps, checking device DRAM use does not grow.

pixi run python scripts/bench/soak.py --steps 3000
"""

import argparse
import time

import torch
import ttnn

from tt_models.common.mesh import open_n300
from tt_models.models.gemma4.checkpoint import Checkpoint
from tt_models.models.gemma4.model import GREEDY, Gemma4TT


def used(mesh: ttnn.MeshDevice):
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return v.total_bytes_allocated_per_bank * v.num_banks / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16])
    args = ap.parse_args()
    if args.steps <= 10:
        ap.error("--steps must be at least 11")
    rows = max(args.batches)
    with open_n300(trace_region_size=100_000_000) as mesh:
        m = Gemma4TT(mesh, Checkpoint(), max_batch=rows)
        pts = m.allocate_kv_cache(rows, 128 + args.steps + 1)
        ids = torch.randint(100, 20000, (128,))
        m.prefill_many([(ids, 0, pts[:, b]) for b in range(rows)])
        for batch in args.batches:
            decoder = m.decoder(batch)
            decoder.load(torch.zeros(batch), torch.full((batch,), -1), pts[:, :batch])
            decoder.capture()
            # chained greedy steps; they rewrite positions an earlier batch used
            decoder.load(
                torch.full((batch,), 5), torch.full((batch,), 128), pts[:, :batch]
            )
            start = None
            t0 = time.time()
            for s in range(args.steps):
                decoder.step(GREEDY)
                decoder.read_tokens()
                if s == 10:
                    start = used(mesh)
            assert start is not None
            print(
                f"batch {batch}: {args.steps} steps in {time.time() - t0:.0f} s, "
                f"DRAM {start:.3f} -> {used(mesh):.3f} GiB/chip",
                flush=True,
            )
        m.release_traces()


if __name__ == "__main__":
    main()

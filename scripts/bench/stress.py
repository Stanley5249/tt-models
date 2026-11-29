"""Device stress test with real weights, for decode stalls.

    pixi run python scripts/bench/stress.py --rows 16 --waves 200

Waves of `--rows` prefills, each followed by traced greedy (every third wave
sampled) steps of `--rows` rows that feed themselves, with the host reading the
tokens one step behind, as the server does. The prefills switch the grid to the
full-grid programs and back, as serving does between prefill and decode. A wave
that takes longer than --stall-seconds prints the stacks of all threads and
exits 1.
"""

import argparse
import faulthandler
import sys
import time

import torch
import ttnn

from tt_models.common.mesh import open_n300
from tt_models.models.gemma4.model import DECODE_BATCHES, GREEDY, SAMPLE, Gemma4TT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--waves", type=int, default=40)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--stall-seconds", type=float, default=60)
    args = ap.parse_args()
    g = torch.Generator().manual_seed(0)
    with open_n300(trace_region_size=80_000_000) as mesh:
        model = Gemma4TT(mesh, max_batch=args.rows, max_seq_len=4096)
        tables = model.allocate_kv_cache(args.rows, 200 + args.steps)
        batches = [b for b in DECODE_BATCHES if b <= model.max_batch]
        # compile everything before the first capture, as the server does
        for batch in batches:
            d = model.decoder(batch)
            d.load(torch.zeros(batch), torch.full((batch,), -1), tables[:, :batch])
            for kind in d.kinds:
                d.step(kind)
        for batch in batches:
            model.decoder(batch).capture()
        rows = model.max_batch
        decoder = model.decoder(rows)
        tables = tables[:, :rows]
        for wave in range(args.waves):
            faulthandler.dump_traceback_later(args.stall_seconds, exit=True)
            t0 = time.perf_counter()
            n = int(torch.randint(64, 200, (1,), generator=g))
            prompts = [
                torch.randint(1000, 200000, (n,), generator=g) for _ in range(args.rows)
            ]
            first = model.prefill_many(
                [(p, 0, tables[:, r]) for r, p in enumerate(prompts)]
            )
            tokens = torch.stack([row.argmax() for row in first])
            kind = SAMPLE if wave % 3 == 2 else GREEDY
            decoder.load(tokens, torch.full((args.rows,), n), tables[:, : args.rows])
            if kind == SAMPLE:
                decoder.load_sampling(
                    [1.0] * rows, [64] * rows, [0.95] * rows, [None] * rows
                )
            t1 = time.perf_counter()
            pending = []
            for _ in range(args.steps):
                decoder.step(kind)
                pending.append(
                    (decoder.copy_out(True, blocking=False), ttnn.record_event(mesh, 0))
                )
                if len(pending) > 1:
                    host, event = pending.pop(0)
                    ttnn.event_synchronize(event)
                    decoder.tokens_from(host)
            host, event = pending.pop(0)
            ttnn.event_synchronize(event)
            decoder.tokens_from(host)
            faulthandler.cancel_dump_traceback_later()
            t2 = time.perf_counter()
            print(
                f"wave {wave} {kind} prompt {n}: prefill {t1 - t0:.2f} s, "
                f"{(t2 - t1) / args.steps * 1e3:.1f} ms per step",
                flush=True,
            )
        model.release_traces()
    print("stress: done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

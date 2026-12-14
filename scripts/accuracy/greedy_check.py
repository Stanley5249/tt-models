"""The greedy step without logits finds the argmax of the full logits (real weights).

    pixi run python scripts/accuracy/greedy_check.py --steps 150

Replays conversations (eval_windows.json) and random tokens, whose next token is
far less certain, at 1, 2, 4, 8 and 16 rows: every position runs a LOGITS step
and a GREEDY step with the same inputs, and their tokens must agree. Then
GREEDY, LOGITS and mixed steps follow their own tokens past the sliding window
without input reloads, next to an inactive row, and must produce the same chains.
Exits 1 on any difference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from tt_models.common.mesh import open_n300
from tt_models.models.gemma4.model import GREEDY, LOGITS, Gemma4TT

if TYPE_CHECKING:
    from collections.abc import Callable


HERE = Path(__file__).resolve().parent
PREFILL = 96
BATCHES = (16, 8, 4, 2, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--random-batches", type=int, default=2)
    args = ap.parse_args()
    sets = json.loads((HERE / "eval_windows.json").read_text())
    rows = [torch.tensor(row) for s in sets.values() for row in s]
    length = PREFILL + args.steps
    torch.manual_seed(0)
    texts = torch.stack([r[:length] for r in rows])
    batches = [texts.repeat(2, 1)[:16]] + [
        torch.randint(1000, 200000, (16, length)) for _ in range(args.random_batches)
    ]
    wrong = total = 0
    with open_n300(trace_region_size=100_000_000) as mesh:
        model = Gemma4TT(mesh, max_batch=16)
        tables = model.allocate_kv_cache(16, 1100)
        for batch in BATCHES:
            decoder = model.decoder(batch)
            decoder.load(
                torch.zeros(batch), torch.full((batch,), -1), tables[:, :batch]
            )
            decoder.capture()
        for number, tokens in enumerate(batches):
            model.prefill_many(
                [(tokens[r, :PREFILL], 0, tables[:, r]) for r in range(16)]
            )
            for batch in BATCHES[number % 2 :: 2] if number else BATCHES:
                decoder = model.decoder(batch)
                bad = 0
                for pos in range(PREFILL, length):
                    inputs = (
                        tokens[:batch, pos],
                        torch.full((batch,), pos),
                        tables[:, :batch],
                    )
                    decoder.load(*inputs)
                    decoder.step(LOGITS)
                    want = decoder.read_logits()[:batch].argmax(-1)
                    decoder.load(*inputs)
                    decoder.step(GREEDY)
                    bad += int((decoder.read_tokens()[:batch] != want).sum())
                    total += batch
                print(f"set {number} batch {batch}: {bad} differ", flush=True)
                wrong += bad
        # three active rows of 1000 tokens and one inactive, over position 1024
        decoder = model.decoder(4)
        prompt = torch.stack([torch.cat([rows[i]] * 8)[:1000] for i in range(3)])
        kinds: dict[str, Callable[[int], str]] = {
            "full": lambda _: LOGITS,
            "greedy": lambda _: GREEDY,
            "mixed": lambda step: LOGITS if step % 3 == 0 else GREEDY,
        }
        chains = {}
        for name, kind in kinds.items():
            first = torch.stack(
                [model.prefill(prompt[r], 0, tables[:, r]).argmax() for r in range(3)]
            )
            decoder.load(
                torch.cat([first, torch.zeros(1)]).long(),
                torch.tensor([1000, 1000, 1000, -1]),
                tables[:, :4],
            )
            out = []
            for step in range(60):
                decoder.step(kind(step))
                out.append(decoder.read_tokens()[:3])
            chains[name] = torch.stack(out)
        for name in ("greedy", "mixed"):
            same = torch.equal(chains[name], chains["full"])
            print(f"chain {name}: {'equal' if same else 'DIFFERENT'}", flush=True)
            wrong += not same
        model.release_traces()
    print(f"greedy tokens: {total - (min(wrong, total))}/{total} equal")
    return 0 if wrong == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

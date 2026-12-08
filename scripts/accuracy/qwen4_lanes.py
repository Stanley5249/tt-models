"""Greedy MTP decode of several prompts in lanes at once vs each prompt alone in its lane.

    pixi run python scripts/accuracy/qwen4_lanes.py --lanes 4 --depth 3

Lanes of the same step configuration must give the same tokens batched and alone. Steps of
different tile heights may split at near-ties.
"""

import argparse
import time
from pathlib import Path

from qwen4_kl import snapshot
from tokenizers import Tokenizer

from tt_models.common.mesh import open_n300
from tt_models.models.qwen4.checkpoint import cache_revision
from tt_models.models.qwen4.model import Entry, Qwen4TT

TEXTS = [
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    "The capital of France is Paris. The capital of Germany is",
    "Write a short poem about the sea:\n",
    "import torch\nimport torch.nn as nn\n\nclass MLP(nn.Module):\n    def __init__(self",
    "Once upon a time, in a small village by the mountains, there lived",
    "SELECT name, count(*) FROM users GROUP BY",
    "1, 1, 2, 3, 5, 8, 13,",
    "The quick brown fox",
]


def decode(model, prompts, lanes, depth, count):
    """Decode `count` tokens in every lane of `lanes` at once: tokens, steps and seconds."""
    out, drafts = {}, {}
    for b in lanes:
        got, d = model.prefill(prompts[b], len(prompts[b]), depth, lane=b)
        out[b], drafts[b] = [got[-1]], d
    steps = 0
    t0 = time.perf_counter()
    while any(len(out[b]) < count for b in lanes):
        live = {
            b: Entry([out[b][-1], *drafts[b]], verify=True)
            for b in lanes
            if len(out[b]) < count
        }
        for b, (got, d) in model.run(live, depth).items():
            out[b] += got
            drafts[b] = d
        steps += 1
    return {b: out[b][:count] for b in lanes}, steps, time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lanes", type=int, default=4)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--count", type=int, default=48)
    args = p.parse_args()
    root = snapshot()
    tok = Tokenizer.from_file(str(root / "tokenizer-compat/tokenizer.json"))
    prompts = [tok.encode(t).ids for t in TEXTS[: args.lanes]]
    with open_n300(trace_region_size=160_000_000) as mesh:
        model = Qwen4TT(
            mesh,
            root,
            Path("cache/qwen4") / cache_revision(root),
            max_seq_len=1024,
            lanes=args.lanes,
        )
        model.prepare(depth=args.depth)
        alone = {}
        for b in range(args.lanes):
            for c in range(args.lanes):
                model.reset(c)
            got, steps, dt = decode(model, prompts, [b], args.depth, args.count)
            alone[b] = got[b]
            print(f"lane {b} alone: {steps} steps, {args.count / dt:.1f} tok/s")
        for c in range(args.lanes):
            model.reset(c)
        lanes = list(range(args.lanes))
        together, steps, dt = decode(model, prompts, lanes, args.depth, args.count)
        rate = args.lanes * args.count / dt
        print(
            f"together: {steps} steps, {rate:.1f} tok/s, {dt / steps * 1e3:.1f} ms/step"
        )
        for b in lanes:
            pairs = zip(together[b], alone[b], strict=True)
            first = next((i for i, (x, y) in enumerate(pairs) if x != y), None)
            print(f"lane {b}: {'same' if first is None else f'differs at {first}'}")


if __name__ == "__main__":
    main()

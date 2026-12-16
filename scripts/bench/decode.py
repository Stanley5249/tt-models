"""Standalone traced decode latency, warm-up excluded.

    pixi run python scripts/bench/decode.py --batches 1 4 16 --steps 100 [--out x.json]

Prefills every row with its own random prompt, so the rows route to different
experts as separate requests do; `--text` takes the prompts from a file instead.
Two loops per batch size:

  fed      every step writes tokens, positions and page tables, runs, and reads
           the tokens back (what vLLM does without async decode)
  chained  the device feeds its own tokens; the host only reads them every step

`--kind` selects the step: greedy (no logits), logits (full FP32 logits read to
the host as well) or sample (the checkpoint's sampling: temperature 1, top-k 64,
top-p 0.95, seeded per row). Exits 1 when fed and chained tokens differ.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import ttnn
from transformers import AutoTokenizer

from tt_models.common.mesh import GUESS_KERNEL_CONFIG, KERNEL_CONFIG, open_n300
from tt_models.models.gemma4.checkpoint import resolve_snapshot
from tt_models.models.gemma4.config import Precision
from tt_models.models.gemma4.model import GREEDY, LOGITS, SAMPLE, Gemma4TT

if TYPE_CHECKING:
    from bench.schemas import Decode

KINDS = {"greedy": GREEDY, "logits": LOGITS, "sample": SAMPLE}


def text_prompts(path: Path, rows: int, length: int) -> torch.Tensor:
    """Rows of consecutive pieces of a text, because experts are easier to guess for a text than for noise."""
    tokenizer = AutoTokenizer.from_pretrained(str(resolve_snapshot()))
    assert tokenizer is not None
    ids = tokenizer.encode(path.read_text(), add_special_tokens=False)
    pieces = torch.tensor(ids[: rows * (length - 1)]).reshape(rows, length - 1)
    return torch.cat([torch.full((rows, 1), tokenizer.bos_token_id), pieces], dim=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--kind", choices=KINDS, default="greedy")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--precision", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text", type=Path, help="prompts from this file, not random")
    ap.add_argument("--expert-guess", type=Path, help="a fit by expert_guess.py")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    kind = KINDS[args.kind]
    rows = max(args.batches)
    results: list[Decode] = []
    equal = True
    ring = GUESS_KERNEL_CONFIG if args.expert_guess else KERNEL_CONFIG
    with open_n300(trace_region_size=100_000_000, kernel_config=ring) as mesh:
        model = Gemma4TT(
            mesh,
            max_batch=rows,
            max_seq_len=args.max_seq_len,
            num_layers=args.layers,
            precision=Precision.parse(args.precision),
            expert_guess=args.expert_guess,
        )
        length = args.prompt_len + args.steps + args.warmup + 1
        tables = model.allocate_kv_cache(rows, length)
        torch.manual_seed(args.seed)
        prompts = torch.randint(1000, 200000, (rows, args.prompt_len))
        if args.text:
            prompts = text_prompts(args.text, rows, args.prompt_len)
        first = torch.stack(
            [model.prefill(prompts[b], 0, tables[:, b]).argmax() for b in range(rows)]
        )
        for batch in args.batches:
            decoder = model.decoder(batch)
            if not decoder.traces:
                decoder.load(
                    torch.zeros(batch), torch.full((batch,), -1), tables[:, :batch]
                )
                decoder.capture()
            n = args.prompt_len
            for mode in ("fed", "chained"):
                tokens = first[:batch]
                times: list[float] = []
                produced: list[list[int]] = []
                decoder.load(tokens, torch.full((batch,), n), tables[:, :batch])
                if kind == SAMPLE:
                    decoder.load_sampling(
                        [1.0] * batch, [64] * batch, [0.95] * batch, list(range(batch))
                    )
                ttnn.synchronize_device(mesh)
                for step in range(args.steps + args.warmup):
                    t0 = time.perf_counter()
                    if mode == "fed":
                        decoder.load(
                            tokens, torch.full((batch,), n + step), tables[:, :batch]
                        )
                    decoder.step(kind)
                    if kind == LOGITS:
                        decoder.read_logits()
                    tokens = decoder.read_tokens()[:batch]
                    times.append(time.perf_counter() - t0)
                    produced.append(tokens.tolist())
                ms = [t * 1e3 for t in times[args.warmup :]]
                row: Decode = {
                    "batch": batch,
                    "kind": args.kind,
                    "mode": mode,
                    "mean_ms": round(statistics.mean(ms), 3),
                    "p50_ms": round(statistics.median(ms), 3),
                    "p99_ms": round(sorted(ms)[int(len(ms) * 0.99)], 3),
                    "tok_s_total": round(batch * 1e3 / statistics.mean(ms), 2),
                    "tokens": produced,
                }
                results.append(row)
                print(
                    json.dumps({k: v for k, v in row.items() if k != "tokens"}),
                    flush=True,
                )
            a, b = results[-2]["tokens"], results[-1]["tokens"]
            equal &= a == b
            print(f"batch {batch}: fed and chained tokens equal: {a == b}", flush=True)
        model.release_traces()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results), newline="\n")
    return int(not equal)


if __name__ == "__main__":
    sys.exit(main())

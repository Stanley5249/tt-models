"""Time decode steps of Inkling 2 Mini or Qwen4 on a fixed text.

    pixi run python scripts/bench/steps.py inkling2 --lanes 4 --rows 4
    tt-warm compare --grid 'reader.cpp:DEPTH = 3=>DEPTH = {}' 2 4 -- scripts/bench/steps.py qwen4 --rows 4

Every step reads the next `rows` tokens of a text, as if all drafts had been accepted. So the steps and their inputs do
not depend on the output, and every version of the model does the same work. Every lane has a text of its own, because
equal texts choose equal experts and take less time.
"""

import argparse
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from tt_models.common.mesh import open_n300

if __package__:
    from .report import report
else:
    from report import report

ROOT = Path(__file__).parents[2]
QWEN4 = "Qwen/Qwen4-35B-A3B", "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
WARMUP = 5  # steps before the timed ones

type Step = Callable[[], list[list[int]]]  # the best token after every row, by lane


def texts(tokenizer: Path, lanes: int, length: int) -> list[list[int]]:
    """Pages of this repository's experiments, which never change."""
    pages = sorted((ROOT / "docs/experiments").glob("2026-11-*.md"))
    text = "\n".join(p.read_text() for p in pages)
    ids = Tokenizer.from_file(str(tokenizer)).encode(text).ids
    if len(ids) < lanes * length:
        raise SystemExit(
            f"the texts have {len(ids)} tokens, but this needs {lanes * length}"
        )
    return [ids[lane * length : (lane + 1) * length] for lane in range(lanes)]


def inkling2(mesh: Any, args: argparse.Namespace, length: int) -> Step:
    """Load the model and record its step."""
    from tt_models.models.inkling2.checkpoint import Checkpoint
    from tt_models.models.inkling2.model import PASS_ROWS, Inkling2
    from tt_models.models.inkling2.steps import Decoder, Job, capture

    ckpt = Checkpoint()
    model = Inkling2(mesh, ckpt, lanes=args.lanes, max_tokens=length, drafter=True)
    model.reserve_all()
    ids = [
        torch.tensor(t) for t in texts(ckpt.root / "tokenizer.json", args.lanes, length)
    ]
    for lane, text in enumerate(ids):
        for at in range(0, args.start, PASS_ROWS):
            model.prefill(lane, text[at : min(at + PASS_ROWS, args.start)], at)
    decoder = Decoder(model, args.lanes, args.rows)
    if not args.eager:
        capture([decoder])
    position = args.start

    def step() -> list[list[int]]:
        nonlocal position
        rows = slice(position, position + args.rows)
        jobs = {i: Job(text[rows].tolist(), position) for i, text in enumerate(ids)}
        position += args.rows
        scores = decoder.step(jobs)
        return [scores[i].tokens[:, 0].tolist() for i in jobs]

    return step


def qwen4(mesh: Any, args: argparse.Namespace, length: int) -> Step:
    """Load the model and record its step."""
    from huggingface_hub import snapshot_download

    from tt_models.models.qwen4.checkpoint import cache_revision
    from tt_models.models.qwen4.model import Entry, Qwen4TT

    if args.lanes > 1 and args.rows > 1:
        raise SystemExit("Qwen4 takes several rows per lane only for its own drafts")
    root = Path(snapshot_download(QWEN4[0], revision=QWEN4[1], local_files_only=True))
    model = Qwen4TT(
        mesh,
        root,
        ROOT / "cache/qwen4" / cache_revision(root),
        max_seq_len=-(-length // 64) * 64,
        lanes=args.lanes,
        mtp=False,
    )
    model.prepare(target=(args.rows,))
    ids = texts(root / "tokenizer-compat/tokenizer.json", args.lanes, length)
    for lane, text in enumerate(ids):
        model.prefill(text, args.start, lane=lane)

    def step() -> list[list[int]]:
        at = [model.lanes[i].position for i in range(args.lanes)]
        rows = {i: Entry(t[at[i] : at[i] + args.rows]) for i, t in enumerate(ids)}
        out = model.run(rows, 0)
        return [out[i][0] for i in rows]

    return step


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", choices=["inkling2", "qwen4"])
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--rows", type=int, default=8, help="tokens per lane and step")
    parser.add_argument(
        "--start", type=int, default=512, help="tokens before the steps"
    )
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument(
        "--eager",
        action="store_true",
        help="enqueue every op in every step instead of replaying a trace, for tt-tape",
    )
    args = parser.parse_args()
    length = args.start + (args.steps + WARMUP + 1) * args.rows
    with open_n300(trace_region_size=400 << 20) as mesh:
        load = {"inkling2": inkling2, "qwen4": qwen4}[args.model]
        step = load(mesh, args, length)
        torch.set_num_threads(1)
        ms: list[float] = []
        output: list[list[list[int]]] = []
        for _ in range(args.steps + WARMUP):
            start = time.perf_counter()
            output.append(step())
            ms.append((time.perf_counter() - start) * 1e3)
    name = f"{args.model} {args.lanes}x{args.rows}"
    report(name, ms[WARMUP:], output)
    times = ms[WARMUP:]
    print(f"{name}: mean {statistics.mean(times):.3f} ms, max {max(times):.3f} ms")


if __name__ == "__main__":
    main()

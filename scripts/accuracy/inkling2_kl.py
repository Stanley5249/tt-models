"""Teacher-forced KL of the Inkling 2 device model against the CPU reference.

`reference` writes the logits of `reference.py` for four texts: three stretches of captured Pi sessions, which hold
tool calls, code and prose, and one page of documentation. They take a few minutes each.

    pixi run python scripts/accuracy/inkling2_kl.py reference /tmp/tt-models/inkling2-kl.pt

`device` computes the same positions, first with prefill passes and then with verify steps. A step feeds a lane
the next `--rows` tokens of its text, and then continues after a random number of them, as if the later ones
had been rejected drafts. Every lane reads a text of its own. Prints the mean KL(reference || device) of the prefill
passes in nats and how often the best token agrees.

    pixi run python scripts/accuracy/inkling2_kl.py device /tmp/tt-models/inkling2-kl.pt --lanes 2 --rows 8
"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import ttnn
from transformers import AutoTokenizer

from tt_models.common.mesh import open_n300
from tt_models.common.sessions import conversation
from tt_models.models.inkling2.checkpoint import Checkpoint
from tt_models.models.inkling2.model import PASS_ROWS, TILE, Inkling2
from tt_models.models.inkling2.reference import Reference
from tt_models.models.inkling2.steps import Decoder, Job, capture

if __package__:
    from .divergence import row_kl
else:
    from divergence import row_kl

ROOT = Path(__file__).parents[2]
SESSIONS = ROOT / "scripts/serve/sessions"


def texts(ckpt: Checkpoint, length: int) -> dict[str, torch.Tensor]:
    """The token ids of every text."""
    tokenizer = AutoTokenizer.from_pretrained(ckpt.root)
    assert tokenizer is not None
    out: dict[str, torch.Tensor] = {}
    for path in sorted(SESSIONS.glob("pi-*.jsonl.gz")):
        ids, turns = conversation(tokenizer, path, 8)
        # the end of the prompt, and the turns after it
        first = max(min(turns[0].prompt, len(ids) - length), 0)
        out[path.name.split(".")[0]] = ids[first : first + length]
    # Keep the docs case identical across edits to the serving guides.
    prompt = ROOT / "scripts/accuracy/qwen4-prompt.txt"
    page = tokenizer(prompt.read_text())["input_ids"]
    out["docs"] = torch.tensor(page[:length])
    return out


def reference(args: argparse.Namespace) -> None:
    """Compute the reference logits."""
    ckpt = Checkpoint()
    model = Reference(ckpt)
    out: dict[str, Any] = {}
    for name, ids in texts(ckpt, args.length).items():
        t0 = time.perf_counter()
        logits = model.logits(model.hidden(ids))
        out[name] = {"ids": ids, "logits": logits.to(torch.float16)}
        print(
            f"{name}: {len(ids)} tokens, {time.perf_counter() - t0:.0f} s", flush=True
        )
        args.file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, args.file)


def pass_logits(model: Inkling2, hidden: ttnn.Tensor, rows: range) -> torch.Tensor:
    """Logits of some rows of a pass."""
    tiles = range(rows.start // TILE * TILE, rows.stop, TILE)
    every = torch.cat([model.logits(hidden, tile, TILE) for tile in tiles])
    return every[rows.start - tiles.start : rows.stop - tiles.start]


def device(args: argparse.Namespace) -> None:
    """Compare prefill passes and verify steps."""
    data: dict[str, Any] = torch.load(args.file, mmap=True)
    names = list(data)[: args.texts]
    draw = random.Random(1)
    length = max(len(data[name]["ids"]) for name in names)
    with open_n300(trace_region_size=400 << 20) as mesh:
        model = Inkling2(mesh, Checkpoint(), lanes=args.lanes, max_tokens=length)
        model.reserve_all()
        for name in names:
            ids, want = data[name]["ids"], data[name]["logits"].float()
            got: list[torch.Tensor] = []
            at = 0
            while at < len(ids):
                # passes that start inside a tile, too
                end = min(
                    at // TILE * TILE + args.pass_rows - draw.choice((0, 13)), len(ids)
                )
                hidden = model.prefill(args.lanes - 1, ids[at:end], at)
                first = at % TILE
                got.append(pass_logits(model, hidden, range(first, first + end - at)))
                at = end
            logits = torch.cat(got)
            kl = row_kl(want, logits)
            same = logits.argmax(-1) == want.argmax(-1)
            report = {
                "text": name,
                "tokens": len(ids),
                "kl_mean": round(float(kl.mean()), 5),
                "kl_median": round(float(kl.median()), 5),
                "kl_p99": round(float(kl.quantile(0.99)), 4),
                "top1": round(float(same.float().mean()), 4),
            }
            print(json.dumps(report), flush=True)
            data[name] |= {"prefill": logits.argmax(-1), "prefill_kl": kl}
        for at in range(0, len(names), args.lanes):
            steps(args, model, {n: data[n] for n in names[at : at + args.lanes]}, draw)


def steps(
    args: argparse.Namespace,
    model: Inkling2,
    batch: dict[str, Any],
    draw: random.Random,
) -> None:
    """Read the second half of the texts in verify steps."""
    decoder = Decoder(model, args.lanes, args.rows)
    if args.trace:
        capture([decoder])
    lanes = dict(enumerate(batch.values()))
    starts: dict[int, int] = {}
    for lane, text in lanes.items():
        half, at = len(text["ids"]) // 2, 0
        while at < half:
            end = min(at + PASS_ROWS, half)
            model.prefill(lane, text["ids"][at:end], at)
            at = end
        starts[lane] = half
    same = {lane: [0, 0, 0] for lane in lanes}  # rows, as the reference, as prefill
    kls: dict[int, list[torch.Tensor]] = {lane: [] for lane in lanes}
    times: list[float] = []
    while len(times) < args.steps:
        jobs = {
            lane: Job(lanes[lane]["ids"][at : at + args.rows].tolist(), at)
            for lane, at in starts.items()
            if at + args.rows < len(lanes[lane]["ids"])
        }
        if not jobs:
            break
        t0 = time.perf_counter()
        scores = decoder.step(jobs)
        times.append(time.perf_counter() - t0)
        for group, (lane, score) in enumerate(scores.items()):
            got = score.tokens[:, 0]
            at, count = starts[lane], same[lane]
            rows = slice(at, at + len(got))
            count[0] += len(got)
            count[1] += int((lanes[lane]["logits"][rows].argmax(-1) == got).sum())
            count[2] += int((lanes[lane]["prefill"][rows] == got).sum())
            logits = decoder.logits(group, len(got))
            pairs = [
                row_kl(lanes[lane]["logits"][rows].float(), logits),
                lanes[lane]["prefill_kl"][rows],
            ]
            kls[lane].append(torch.stack(pairs))
            starts[lane] += draw.randint(1, len(got))
    for name, (rows, as_reference, as_prefill), pairs in zip(
        batch, same.values(), kls.values(), strict=True
    ):
        ours, prefill = torch.cat(pairs, 1)
        report = {
            "text": name,
            "step_rows": rows,
            "top1": round(as_reference / rows, 4),
            "as_prefill": round(as_prefill / rows, 4),
            "kl_mean": round(float(ours.mean()), 4),
            "kl_median": round(float(ours.median()), 4),
            "prefill_kl_mean": round(float(prefill.mean()), 4),
            "prefill_kl_median": round(float(prefill.median()), 4),
            "step_ms": round(sorted(times)[len(times) // 2] * 1e3, 1),
        }
        print(json.dumps(report), flush=True)


def main() -> None:
    """Run the chosen half."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(required=True)
    one = sub.add_parser("reference")
    one.add_argument("file", type=Path)
    one.add_argument("--length", type=int, default=1536)
    one.set_defaults(run=reference)
    two = sub.add_parser("device")
    two.add_argument("file", type=Path)
    two.add_argument("--lanes", type=int, default=2)
    two.add_argument("--rows", type=int, default=8)
    two.add_argument("--steps", type=int, default=100)
    two.add_argument(
        "--pass-rows",
        type=int,
        default=PASS_ROWS,
        choices=range(TILE, PASS_ROWS + 1, TILE),
    )
    two.add_argument("--texts", type=int, default=None)
    two.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    two.set_defaults(run=device)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

"""Measure how many drafts of Inkling 2 Mini's block drafter the model would accept.

    pixi run python scripts/bench/inkling2_drafts.py --tokens 512

The model continues the prompts of captured Pi sessions on the device, with greedy decoding. Then it reads its
own output again in prefill passes, which also return the features that the drafter needs. The drafter runs on
the CPU, see `draft_reference.py`. Prints how many of the seven drafts match, at every position that a run
of verify steps would start from.
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
import ttnn
from transformers import AutoTokenizer

from tt_models.common.mesh import open_n300
from tt_models.common.sessions import conversation
from tt_models.models.inkling2.checkpoint import Checkpoint
from tt_models.models.inkling2.draft_reference import DRAFTS, Drafter
from tt_models.models.inkling2.model import PASS_ROWS, TILE, Decoder, Inkling2

SESSIONS = Path(__file__).parents[1] / "serve/sessions"


@dataclass
class Reply:
    """A prompt with the reply of the model, and the features of both."""

    name: str
    ids: torch.Tensor
    features: torch.Tensor
    prompt: int


def prefill(
    model: Inkling2, slot: int, ids: torch.Tensor
) -> tuple[ttnn.Tensor, torch.Tensor]:
    """Read a sequence into a slot. Returns the last pass and the features [T, 4, H]."""
    features: list[torch.Tensor] = []
    at = 0
    while True:
        end = min(at // TILE * TILE + PASS_ROWS, len(ids))
        model.features = []
        hidden = model.prefill(slot, ids[at:end], at)
        rows = slice(at % TILE, at % TILE + end - at)
        taken = [*model.features, hidden]
        features.append(
            torch.stack(
                [
                    ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()[0, 0, rows]
                    for t in taken
                ],
                1,
            )
        )
        if end == len(ids):
            return hidden, torch.cat(features)
        at = end


def main() -> None:
    """Generate, read again and draft."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tokens", type=int, default=512, help="longest reply")
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--turns", type=int, default=6, help="requests per session")
    parser.add_argument("--max-tokens", type=int, default=32768, help="tokens per slot")
    parser.add_argument("--save", type=Path, help="keep the sequences and features")
    args = parser.parse_args()
    ckpt = Checkpoint()
    tokenizer = AutoTokenizer.from_pretrained(ckpt.root)
    assert tokenizer is not None
    prompts: list[tuple[str, torch.Tensor]] = []
    for path in sorted(SESSIONS.glob("pi-*.jsonl.gz")):
        ids, turns = conversation(tokenizer, path, args.turns)
        prompts += [
            (f"{path.name.split('.')[0]} turn {n}", ids[: turn.prompt])
            for n, turn in enumerate(turns)
            if turn.prompt + args.tokens <= args.max_tokens
        ]
    replies: list[Reply] = []
    with open_n300(trace_region_size=400 << 20) as mesh:
        model = Inkling2(mesh, ckpt, lanes=args.slots, max_tokens=args.max_tokens)
        model.reserve_all()
        decoder = Decoder(model)
        decoder.capture()
        for at in range(0, len(prompts), args.slots):
            batch = prompts[at : at + args.slots]
            outputs = generate(
                model,
                decoder,
                [ids for _, ids in batch],
                args.tokens,
                tokenizer.eos_token_id,
            )
            for slot, ((name, ids), output) in enumerate(
                zip(batch, outputs, strict=True)
            ):
                whole = torch.cat([ids, torch.tensor(output)])
                replies.append(
                    Reply(name, whole, prefill(model, slot, whole)[1], len(ids))
                )
    if args.save:
        torch.save([vars(reply) for reply in replies], args.save)
    measure(Drafter(ckpt), replies)


def generate(
    model: Inkling2,
    decoder: Decoder,
    prompts: list[torch.Tensor],
    limit: int,
    stop: int,
) -> list[list[int]]:
    """Continue every prompt greedily until its stop token, which the reply includes."""
    replies: list[list[int]] = []
    for slot, ids in enumerate(prompts):
        hidden, _ = prefill(model, slot, ids)
        row = (len(ids) - 1) % TILE + (hidden.shape[2] // TILE - 1) * TILE
        replies.append([int(model.logits(hidden, row).argmax())])
    for n in range(limit - 1):
        # A slot whose reply has ended stays out of the step. Text after the stop token is nothing
        # that a server would generate, so it must not count.
        live = [reply[-1] != stop for reply in replies]
        if not any(live):
            break
        starts = {s: len(prompts[s]) + n for s, on in enumerate(live) if on}
        best = decoder.step({s: [replies[s][-1]] for s in starts}, starts)
        for slot, (token,) in best.items():
            replies[slot].append(token)
    return replies


def measure(drafter: Drafter, replies: list[Reply]) -> None:
    """Walk over each reply as a verify loop would, and count the accepted drafts."""
    total: Counter[int] = Counter()
    for reply in replies:
        ids, taps = reply.ids, reply.features
        context = drafter.context(taps)
        kept: Counter[int] = Counter()
        at = reply.prompt  # position of the anchor
        while at + 1 < len(ids):
            tokens, _ = drafter.draft(int(ids[at]), at, context, taps[at - 1])
            truth = ids[at + 1 : at + 1 + DRAFTS].tolist()
            n = 0
            while n < len(truth) and tokens[n] == truth[n]:
                n += 1
            # The model adds a token of its own after the accepted drafts, unless the reply ends there.
            kept[min(n + 1, len(ids) - 1 - at)] += 1
            at += n + 1
        total += kept
        report(reply.name, reply.prompt, kept)
    report("all", 0, total)


def report(name: str, prompt: int, kept: Counter[int]) -> None:
    """Print the steps of a reply, by the number of tokens they produced."""
    steps = sum(kept.values())
    tokens = sum(n * count for n, count in kept.items())
    print(
        json.dumps(
            {
                "reply": name,
                "prompt": prompt,
                "tokens": tokens,
                "steps": steps,
                "tokens_per_step": round(tokens / max(steps, 1), 2),
                "steps_by_tokens": [kept[n] for n in range(1, DRAFTS + 2)],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

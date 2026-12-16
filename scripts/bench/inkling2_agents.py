"""Replay concurrent Pi coding agents on Inkling 2 Mini, without a server.

    pixi run python scripts/bench/inkling2_agents.py --turns 6

Each agent owns a sequence slot and continues its conversation there. The prompts and the replies are
the captured ones of `scripts/serve/sessions`: the model decodes every reply token, but reads the captured
token next, so two runs do the same work. Between turns an agent waits as if its tools ran.

Every step runs one prefill pass of the oldest waiting prompt and one decode step of the running replies,
as the vLLM scheduler would with a budget of one pass. The flight recorder gets the events of a serving
engine, so `tt-scope requests` works on the recording.
"""

import argparse
import gzip
import json
import random
import statistics
import time
from dataclasses import dataclass, field
from itertools import islice, pairwise
from pathlib import Path
from typing import cast

import torch
import ttnn
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from tt_models.common.mesh import open_n300
from tt_models.models.inkling2.checkpoint import Checkpoint
from tt_models.models.inkling2.model import LAGS, PASS_ROWS, Decoder, Inkling2

SESSIONS = Path(__file__).parents[1] / "serve/sessions"
TILE = 32


@dataclass
class Turn:
    """One request: the conversation up to `prompt`, then `reply` tokens."""

    prompt: int
    reply: int


@dataclass
class Agent:
    """A conversation in a slot of the model."""

    slot: int
    ids: torch.Tensor
    turns: list[Turn]
    draw: random.Random
    done: int = 0  # tokens whose state the model holds
    turn: int = -1
    wake: float = 0.0
    arrived: float = 0.0
    first: float = 0.0
    rows: list[dict[str, float]] = field(default_factory=list)

    @property
    def name(self) -> str:
        """The id of the current request."""
        return f"agent{self.slot}-turn{self.turn}"


def conversation(
    tokenizer: PreTrainedTokenizerBase, path: Path, turns: int
) -> tuple[torch.Tensor, list[Turn]]:
    """The tokens of a captured session and its requests."""
    prompts: list[list[int]] = []
    replies: list[int] = []
    with gzip.open(path, "rt") as lines:
        records = [json.loads(line) for line in islice(lines, turns + 1)]
    for record in records:
        messages = record["request"]["messages"]
        for message in messages:
            for call in message.get("tool_calls") or []:
                call["function"]["arguments"] = json.loads(
                    call["function"]["arguments"]
                )
        prompt = tokenizer.apply_chat_template(
            messages,
            tools=record["request"].get("tools"),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        prompts.append(cast("list[int]", prompt))
        replies.append(record["completion_tokens"])
    for a, b in pairwise(prompts):
        assert b[: len(a)] == a, "a prompt does not continue the last one"
    return torch.tensor(prompts[-1]), [
        Turn(len(a), min(reply, len(b) - len(a)))
        for a, b, reply in zip(prompts, prompts[1:], replies, strict=False)
    ]


class Events:
    """The events of a serving engine, when a flight recorder runs."""

    def __init__(self) -> None:
        """Find the recorder."""
        recorder = getattr(ttnn._ttnn, "flight_recorder", None)
        self.recorder = recorder if recorder and recorder.enabled() else None

    def instant(self, name: str, args: list[int], text: str) -> None:
        """Record a moment."""
        if self.recorder:
            self.recorder.instant(name, [*args, 0, 0, 0, 0][:4], text)

    def step(self, start: int, args: list[int], text: str) -> None:
        """Record a step of the engine."""
        if self.recorder:
            self.recorder.span(
                "model.execute", start, self.recorder.now_ns(), args, text
            )


def run(  # noqa: PLR0912 - one loop, as in an engine
    model: Inkling2, decoder: Decoder, agents: list[Agent], tool_time: float
) -> dict[str, float]:
    """Serve all turns of all agents."""
    events = Events()
    waiting: list[Agent] = []
    running: list[Agent] = []
    number = passes = steps = 0
    begin = time.perf_counter()
    for agent in agents:
        agent.wake = begin + 0.5 * agent.slot

    def first_token(agent: Agent) -> None:
        agent.first = time.perf_counter()
        running.append(agent)

    while any(a.turn < len(a.turns) for a in agents):
        now = time.perf_counter()
        for agent in agents:
            if agent.wake and now >= agent.wake:
                agent.turn, agent.wake, agent.arrived = agent.turn + 1, 0.0, now
                if agent.turn < len(agent.turns):
                    waiting.append(agent)
                    prompt = agent.turns[agent.turn].prompt
                    events.instant("request.arrived", [prompt], agent.name)
                    events.instant(
                        "request.scheduled",
                        [agent.slot, prompt, agent.done, prompt],
                        agent.name,
                    )
        if not waiting and not running:
            time.sleep(0.001)
            continue
        start = time.monotonic_ns()
        number += 1
        work = [f"{a.slot}:{a.done}-{a.done + 1}d" for a in running]
        rows, batch = len(running), list(running)
        prefilled = 0
        if waiting:
            agent = waiting[0]
            prompt = agent.turns[agent.turn].prompt
            # a pass covers whole tiles of positions, so a later one starts on a tile
            end = min(agent.done // TILE * TILE + PASS_ROWS, prompt)
            prefilled = end - agent.done
            work.append(f"{agent.slot}:{agent.done}-{end}")
            hidden = model.prefill(agent.slot, agent.ids[agent.done : end], agent.done)
            passes += 1
            if end == prompt:
                model.logits(hidden, (end - 1) - agent.done // TILE * TILE)
                waiting.pop(0)
                first_token(agent)
            agent.done = end
        if batch:
            positions, tokens = [-1] * model.slots, [0] * model.slots
            for a in batch:
                positions[a.slot], tokens[a.slot] = a.done, int(a.ids[a.done])
            decoder.step(tokens, positions)
            steps += 1
            for a in batch:
                a.done += 1
        events.step(
            start, [number, rows, int(prefilled > 0), prefilled], " ".join(work)
        )
        now = time.perf_counter()
        for a in list(running):
            turn = a.turns[a.turn]
            if a.done >= turn.prompt + turn.reply - 1:
                running.remove(a)
                events.instant("request.released", [], a.name)
                a.rows.append(
                    {
                        "prompt": turn.prompt,
                        "output": turn.reply,
                        "ttft_s": a.first - a.arrived,
                        "decode_s": now - a.first,
                    }
                )
                a.wake = now + a.draw.expovariate(1 / tool_time)
    wall = time.perf_counter() - begin
    rows = [r for a in agents for r in a.rows]
    ttfts = sorted(r["ttft_s"] for r in rows)
    return {
        "agents": len(agents),
        "requests": len(rows),
        "wall_s": round(wall, 2),
        "passes": passes,
        "steps": steps,
        "output_tok_s": round(sum(r["output"] for r in rows) / wall, 1),
        "ttft_median_s": round(statistics.median(ttfts), 3),
        "ttft_p95_s": round(ttfts[int(0.95 * (len(ttfts) - 1))], 3),
        "decode_tok_s_median": round(
            statistics.median(
                (r["output"] - 1) / r["decode_s"] for r in rows if r["output"] > 1
            ),
            1,
        ),
    }


def main() -> None:
    """Load the model and replay the agents."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument(
        "--tool-time", type=float, default=0.5, help="mean s between turns"
    )
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    args = parser.parse_args()
    checkpoint = Checkpoint()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint.root)
    assert tokenizer is not None
    paths = sorted(SESSIONS.glob("pi-*.jsonl.gz"))
    agents = [
        Agent(
            i,
            *conversation(tokenizer, paths[i % len(paths)], args.turns),
            random.Random(1000 + i),
        )
        for i in range(args.agents)
    ]
    with open_n300(trace_region_size=400 << 20) as mesh:
        model = Inkling2(
            mesh, checkpoint, args.cache, args.agents, max_tokens=args.max_tokens
        )
        decoder = Decoder(model)
        decoder.capture()
        for rows in range(TILE, PASS_ROWS + 1, TILE):  # compile every pass size
            model.logits(model.prefill(0, agents[0].ids[: rows - LAGS]), 0)
        print(json.dumps(run(model, decoder, agents, args.tool_time)), flush=True)


if __name__ == "__main__":
    main()

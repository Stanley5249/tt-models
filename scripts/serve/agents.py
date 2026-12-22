"""Run several Pi coding agents against a local server at once, from captured sessions.

    pixi run python scripts/serve/agents.py --model gemma4 --agents 4
    pixi run python scripts/serve/agents.py --model gemma4 --agents 4 --turns 12 --events <dir>

Each agent replays one session as `replay.py` does, so its requests continue the conversation that
the server holds. Agents share the system prompt and the tools, as Pi's do, and then diverge: each
gets its own task line. Between a reply and the next request an agent waits as if its tools ran.
The waits and the start times come from a fixed seed, so two runs offer the same load.

It prints each agent's totals and what a user of the server feels: the time to the first token, the
decode rate, and the output tokens per second over all agents.

`--events` writes one JSON line per turn to `<dir>/<pid>/events.jsonl`, on the clock that
tt-metal's flight recorder uses. The turn's text is the X-Request-Id sent by the client.
Look for that value inside the engine request ID, which can add a prefix and suffix.
"""

import argparse
import json
import os
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO

import httpx

if __package__:
    from .replay import load, replay, substitute
else:
    from replay import load, replay, substitute

SESSIONS = Path(__file__).parent / "sessions"
DEFAULT_SESSIONS = (SESSIONS / "pi-fix-bug.jsonl.gz", SESSIONS / "pi-feature.jsonl.gz")


@dataclass(frozen=True)
class Turn:
    """One request of one agent."""

    agent: int
    turn: int
    prompt: int
    output: int
    start_ns: int
    ttft_s: float
    total_s: float

    @property
    def decode_tok_s(self) -> float | None:
        decode = self.total_s - self.ttft_s
        return (self.output - 1) / decode if decode > 0 and self.output > 1 else None


class EventLog:
    """Appends turns to a file that a timeline collector can follow."""

    def __init__(self, directory: Path | None):
        self.lock = threading.Lock()
        self.file: TextIO | None = None
        if directory is not None:
            own = directory / f"{os.getpid()}"
            own.mkdir(exist_ok=True)
            self.file = (own / "events.jsonl").open("a", newline="\n")

    def span(self, name: str, agent: int, start_ns: int, text: str, *args: int) -> None:
        if self.file is None:
            return
        line = {
            "name": name,
            "thread": agent,
            "start_ns": start_ns,
            "end_ns": time.monotonic_ns(),
            "args": args,
            "text": text,
        }
        with self.lock:
            self.file.write(json.dumps(line) + "\n")
            self.file.flush()


def run_agent(
    agent: int, args: argparse.Namespace, events: EventLog, start: threading.Barrier
) -> list[Turn]:
    """Replay one session as agent number `agent`."""
    draw = random.Random(1000 + agent)
    records = load(args.sessions[agent % len(args.sessions)])[: args.turns or None]
    replies: dict[int, dict[str, object]] = {}
    turns: list[Turn] = []
    start.wait()
    time.sleep(args.stagger * agent)
    with httpx.Client(timeout=1800) as client:
        for number, record in enumerate(records):
            messages = record["request"]["messages"]
            body: dict[str, object] = dict(record["request"])
            sent = [replies.get(k, m) for k, m in enumerate(messages)]
            task = dict(sent[1])
            task["content"] = f"Work in checkout {agent}.\n\n{flatten(task['content'])}"
            body["messages"] = [sent[0], task, *sent[2:]]
            body["model"] = args.model
            body["temperature"] = 0
            body["stream_options"] = {"include_usage": True}
            name = f"agent{agent}-turn{number}"
            begin = time.monotonic_ns()
            got = replay(client, args.url, body, {"X-Request-Id": name})
            usage = got["usage"]
            events.span("agent.turn", agent, begin, name, number, usage.prompt_tokens)
            turns.append(
                Turn(
                    agent=agent,
                    turn=number,
                    prompt=usage.prompt_tokens,
                    output=usage.completion_tokens,
                    start_ns=begin,
                    ttft_s=got["first"],
                    total_s=got["total"],
                )
            )
            if number + 1 < len(records):
                at = len(messages)
                captured = records[number + 1]["request"]["messages"][at]
                message = substitute(captured, got["message"])
                if message is not None:
                    replies[at] = message
                begin = time.monotonic_ns()
                time.sleep(
                    draw.expovariate(1 / args.tool_time) if args.tool_time else 0
                )
                events.span("agent.tools", agent, begin, name)
    return turns


def flatten(content: object) -> str:
    """A message's text, which Pi sends as a string or as text parts."""
    if isinstance(content, str):
        return content
    assert isinstance(content, list)
    return "".join(part["text"] for part in content)


def summarize(turns: list[Turn]) -> dict[str, object]:
    first = min(t.start_ns for t in turns)
    wall = max(t.start_ns / 1e9 + t.total_s for t in turns) - first / 1e9
    rates = [r for t in turns if (r := t.decode_tok_s) is not None]
    ttfts = sorted(t.ttft_s for t in turns)
    return {
        "agents": len({t.agent for t in turns}),
        "requests": len(turns),
        "wall_s": round(wall, 2),
        "output_tokens": sum(t.output for t in turns),
        "output_tok_s": round(sum(t.output for t in turns) / wall, 1),
        "ttft_median_s": round(statistics.median(ttfts), 3),
        "ttft_p95_s": round(ttfts[int(0.95 * (len(ttfts) - 1))], 3),
        "decode_tok_s_median": round(statistics.median(rates), 1),
        "busy_s_mean_per_agent": round(
            sum(t.total_s for t in turns) / len({t.agent for t in turns}), 2
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="the served model name")
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--turns", type=int, default=0, help="only the first N of each")
    ap.add_argument("--stagger", type=float, default=0.5, help="s between starts")
    ap.add_argument("--tool-time", type=float, default=0.5, help="mean s between turns")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--events", type=Path, help="where to write <pid>/events.jsonl")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sessions", type=Path, nargs="+", default=DEFAULT_SESSIONS)
    args = ap.parse_args()
    events = EventLog(args.events)
    start = threading.Barrier(args.agents)
    with ThreadPoolExecutor(args.agents) as pool:
        runs = [
            pool.submit(run_agent, i, args, events, start) for i in range(args.agents)
        ]
        turns = [turn for run in runs for turn in run.result()]
    summary = summarize(turns)
    print(json.dumps(summary))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        rows = [asdict(t) for t in turns]
        args.out.write_text(json.dumps({"summary": summary, "turns": rows}, indent=1))


if __name__ == "__main__":
    main()

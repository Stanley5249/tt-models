"""Replay a captured agent session against a local server, request by request.

    pixi run python scripts/serve/replay.py scripts/serve/sessions/pi-fix-bug.jsonl.gz
    pixi run python scripts/serve/replay.py <session> --out /tmp/tt-models/serve/replay.json

A session holds one JSON line per chat request, as an agent sent it, with the completion tokens
the capture produced (`completion_tokens`). Each request is replayed in order with streaming. As
an agent does, the replay sends the server's own replies back as the assistant turns of the later
requests, so each request continues the conversation that the server holds, while the user and
tool turns stay as captured. A reply keeps the captured tool call ids; when it makes a different
number of tool calls than the capture, the captured turn stays and the server misses its state.
The greedy sessions set temperature 0; `--greedy` forces it for others.

Per request it prints the prompt tokens, the time to the first token, the output tokens and the
decode rate over the rest of the stream, and whether the reply kept the captured tool calls; at
the end the totals: output tokens over the wall time of all requests, which is what an agent's
user waits for.
"""

import argparse
import gzip
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

import httpx

if __package__:
    from .api import Usage, chunks
else:
    from api import Usage, chunks

if TYPE_CHECKING:
    from serve.schemas import Replay, Request


class CapturedMessage(TypedDict):
    tool_calls: NotRequired[list[dict[str, str]] | None]


class CapturedRequest(TypedDict):
    messages: list[CapturedMessage]


class Record(TypedDict):
    request: CapturedRequest
    completion_tokens: int


class Reply(TypedDict):
    role: str
    content: str | None
    reasoning: NotRequired[str]
    tool_calls: list[dict[str, str]]


class Turn(TypedDict):
    first: float
    last: float
    total: float
    message: Reply
    usage: Usage


class Totals:
    """Session rates include the time to finish each stream."""

    def __init__(self, rows: list["Request"]):
        self.wall = sum(r["total"] for r in rows)
        self.ttft = sum(r["ttft"] for r in rows)
        self.output = sum(r["output"] for r in rows)
        self.overall_tok_s = self.output / self.wall
        self.decode_tok_s = (self.output - len(rows)) / (self.wall - self.ttft)


def load(path: Path) -> list[Record]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def replay(
    client: httpx.Client,
    url: str,
    body: dict[str, object],
    headers: dict[str, str] | None = None,
) -> Turn:
    """Stream one request and return its timing, usage and reply message."""
    t0 = time.perf_counter()
    first = last = None
    usage = None
    content = reasoning = ""
    calls: dict[int, dict[str, str]] = {}
    with client.stream("POST", url, json=body, headers=headers) as r:
        r.raise_for_status()
        for chunk in chunks(r):
            if chunk.usage:
                usage = chunk.usage
            for choice in chunk.choices:
                delta = choice.delta
                if delta is None:
                    continue
                thought = (delta.reasoning or "") + (delta.reasoning_content or "")
                if not (delta.content or thought or delta.tool_calls):
                    continue
                content += delta.content or ""
                reasoning += thought
                for call in delta.tool_calls or []:
                    slot = calls.setdefault(call.index, {"name": "", "arguments": ""})
                    if call.function:
                        slot["name"] += call.function.name or ""
                        slot["arguments"] += call.function.arguments or ""
                last = time.perf_counter() - t0
                if first is None:
                    first = last
    if first is None or last is None:
        raise ValueError("the stream ended without a token or tool call")
    message: Reply = {
        "role": "assistant",
        "content": content or None,
        "tool_calls": [calls[i] for i in sorted(calls)],
    }
    if reasoning:
        message["reasoning"] = reasoning
    return {
        "first": first,
        "last": last,
        "total": time.perf_counter() - t0,
        "message": message,
        "usage": Usage.model_validate(usage),
    }


def substitute(captured: CapturedMessage, reply: Reply) -> dict[str, object] | None:
    """The captured assistant turn with the server's reply in it, or None if the calls differ."""
    ids = captured.get("tool_calls") or []
    if len(ids) != len(reply["tool_calls"]):
        return None
    message: dict[str, object] = {k: v for k, v in reply.items() if k != "tool_calls"}
    if ids:
        message["tool_calls"] = [
            {
                "id": c["id"],
                "type": "function",
                "function": {**f, "arguments": compact(f["arguments"])},
            }
            for c, f in zip(ids, reply["tool_calls"])
        ]
    return message


def compact(arguments: str) -> str:
    """Tool call arguments as a JavaScript agent sends them back, with JSON.stringify."""
    try:
        return json.dumps(
            json.loads(arguments), separators=(",", ":"), ensure_ascii=False
        )
    except json.JSONDecodeError:
        return arguments


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", help="served model, if not the captured one")
    ap.add_argument("--greedy", action="store_true", help="temperature 0")
    ap.add_argument("--limit", type=int, default=0, help="only the first N requests")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    requests = load(args.session)[: args.limit or None]
    # Map each message index to the server's assistant turn.
    replies: dict[int, dict[str, object]] = {}
    rows: list[Request] = []
    with httpx.Client(timeout=1800) as client:
        for i, rec in enumerate(requests):
            messages = rec["request"]["messages"]
            body: dict[str, object] = dict(rec["request"])
            body["messages"] = [replies.get(k, m) for k, m in enumerate(messages)]
            body["stream_options"] = {
                "include_usage": True,
                "continuous_usage_stats": False,
            }
            if args.model:
                body["model"] = args.model
            if args.greedy:
                body["temperature"] = 0
            got = replay(client, args.url, body)
            kept = None
            if i + 1 < len(requests):
                at = len(messages)
                captured = requests[i + 1]["request"]["messages"][at]
                message = substitute(captured, got["message"])
                kept = message is not None
                if message is not None:
                    replies[at] = message
            output = got["usage"].completion_tokens
            decode = got["last"] - got["first"]
            row: Request = {
                "prompt": got["usage"].prompt_tokens,
                "output": output,
                "captured": rec["completion_tokens"],
                "ttft": got["first"],
                "total": got["total"],
                "kept": kept,
                "decode_tps": (output - 1) / decode if decode > 0 else None,
            }
            rows.append(row)
            tps = f"{row['decode_tps']:6.1f}" if row["decode_tps"] else "     -"
            print(
                f"{i:3d} prompt {row['prompt']:6d} ttft {row['ttft']:6.2f} s  out {row['output']:5d} "
                f"({row['captured']:5d})  decode {tps} tok/s{'  calls differ' if kept is False else ''}",
                flush=True,
            )
    totals = Totals(rows)
    print(
        f"total: {len(rows)} requests, {totals.output} output tokens in {totals.wall:.1f} s = "
        f"{totals.overall_tok_s:.1f} tok/s; ttft {totals.ttft:.1f} s; decode {totals.decode_tok_s:.1f} tok/s"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result: Replay = {"session": str(args.session), "requests": rows}
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

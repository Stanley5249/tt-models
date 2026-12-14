"""What the serve scripts and the suite read from a vLLM server: completions, streamed or
whole, and the counters in /metrics.

Only the fields the scripts use are declared; pydantic ignores the rest.
"""

import json
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field


class Function(BaseModel):
    name: str | None = None
    arguments: str | None = None


class ToolCall(BaseModel):
    index: int = 0
    function: Function | None = None

    @property
    def name(self) -> str:
        return (self.function and self.function.name) or ""

    @property
    def has_object_arguments(self) -> bool:
        """Whether the arguments are a JSON object, as a tool expects."""
        try:
            arguments = json.loads((self.function and self.function.arguments) or "")
        except json.JSONDecodeError:
            return False
        return isinstance(arguments, dict)


class Delta(BaseModel):
    content: str | None = None
    reasoning: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] | None = None


class Message(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] = []


class Logprobs(BaseModel):
    top_logprobs: list[dict[str, float]]


class Choice(BaseModel):
    text: str | None = None  # /v1/completions
    delta: Delta | None = None  # /v1/chat/completions, streamed
    message: Message | None = None  # /v1/chat/completions, whole
    token_ids: list[int] | None = None
    logprobs: Logprobs | None = None
    finish_reason: str | None = None


class Chunk(BaseModel):
    choices: list[Choice] = []
    usage: dict[str, Any] | None = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int


class Completion(BaseModel):
    """A response without streaming."""

    choices: list[Choice] = Field(min_length=1)
    usage: Usage

    @property
    def message(self) -> Message:
        """The first choice's chat message."""
        message = self.choices[0].message
        if message is None:
            raise ValueError("the response has no chat message")
        return message

    @property
    def token_ids(self) -> list[int]:
        """The first choice's token ids, which the request must ask for."""
        ids = self.choices[0].token_ids
        if ids is None:
            raise ValueError("the response has no token ids")
        return ids


class Tokens(BaseModel):
    """A /tokenize response."""

    tokens: list[int]


def chunks(response: httpx.Response) -> Iterator[Chunk]:
    """The chunks of a streamed response, without the final `[DONE]`."""
    for line in response.iter_lines():
        if chunk := _parse(line):
            yield chunk


async def achunks(response: httpx.Response) -> AsyncIterator[Chunk]:
    async for line in response.aiter_lines():
        if chunk := _parse(line):
            yield chunk


def _parse(line: str) -> Chunk | None:
    if not line.startswith("data: ") or line == "data: [DONE]":
        return None
    return Chunk.model_validate_json(line.removeprefix("data: "))


def counters(text: str) -> dict[str, float]:
    """Each metric in a /metrics page, summed over its label sets."""
    totals: defaultdict[str, float] = defaultdict(float)
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, _, value = line.rpartition(" ")
            totals[name.partition("{")[0]] += float(value)
    return dict(totals)


def metrics(url: str, timeout: float = 30) -> dict[str, float]:
    response = httpx.get(f"{url}/metrics", timeout=timeout)
    response.raise_for_status()
    return counters(response.text)


class Engine(BaseModel):
    """The counters that show whether the engine moves. The step counter also advances on each
    prefill chunk."""

    model_config = ConfigDict(validate_by_name=True)  # aliases are the metric names

    steps: float = Field(0, alias="vllm:iteration_tokens_total_count")
    running: float = Field(0, alias="vllm:num_requests_running")
    waiting: float = Field(0, alias="vllm:num_requests_waiting")
    generated: float = Field(0, alias="vllm:generation_tokens_total")

    @property
    def busy(self) -> bool:
        return self.running + self.waiting > 0


def wait_idle(url: str, timeout: float = 30) -> None:
    """Check running and queued requests in the same sample."""
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        if not Engine.model_validate(metrics(url, remaining)).busy:
            return
        time.sleep(0.05)
    raise TimeoutError(f"the engine still had requests after {timeout:.0f} s")

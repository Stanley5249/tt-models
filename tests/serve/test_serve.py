"""Request lifecycle checks against a running server: outputs must not depend on what else the
server is doing. Run them with `pytest -m "server and not small_pool"` while `just serve-gemma4`
runs, or pass `--serve-url` and `--serve-model` for another server. Every check but tools compares greedy token
ids with the same request run alone:

- isolation: sixteen chat prompts at once (four prompts, each stopping at four lengths), so decode
  replays every active row count up to 16 while the others are mid-sequence and rows share
  experts. Steps of different widths round differently, so a request may take another branch at
  a near-tie. The reference runs each alone with its top-5 logprobs; a batched request passes if
  it agrees up to its first difference, where its token is among the reference's top 5 and less
  than TIE below the best. It catches another request's state only where that moves a token by
  more than TIE;
- raw: a raw token prompt (no <bos>, flat logits, the investigation's failing case), with
  temperature 0 set explicitly;
- arrival: an 8K-token prompt arrives while a stream decodes; reports the stream's longest gap
  between tokens;
- cancel: a stream closed after its first token, then a request in its place;
- prefix: a second chat turn that extends the first, with the prefix cache and with a cache_salt
  that misses it; reports TTFT and the agreeing tokens. A hit reads BFP8 K/V from the cache where
  the fresh prefill used BF16 rows, so a near-tie can flip a late token: only the first 16 tokens
  must agree;
- recompute: a prompt again from the prefix cache, after other prompts took the place of its newest
  snapshot. The server recomputes a part of it in the same chunks as the first run, so the
  logprobs must be equal, not only close;
- seeded: a sampled request with a seed, twice;
- preempt (marked `small_pool`, for a server with a small pool, see test_preempt): four requests that outgrow a small KV
  pool together, so vLLM preempts and resumes some;
- tools: tool_choice auto, required and named, with and without thinking: a required or named
  choice must return a call (the named one) even for a prompt that needs no tool, and auto must
  still answer such a prompt in text. Also checks streamed forced calls. Use the Python frontend
  for enforcement through the Gemma 4 structural tag (vllm-project/vllm#53363).

Run with `-s` to see each comparison as it happens.
"""

import itertools
import json
import random
import threading
import time
from collections.abc import Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

import httpx
import pytest
from pydantic import BaseModel
from serve.api import Chunk, Completion, Tokens, chunks, metrics, wait_idle

from tt_models.models.gemma4.checkpoint import resolve_snapshot

pytestmark = pytest.mark.server

PROMPTS = [
    "Name the three primary colors of paint.",
    "Write a short Python function that reverses a string.",
    "In one sentence, what did the Apollo 11 mission achieve?",
    "Write a haiku about autumn rain.",
]
LENGTHS = [64, 48, 32, 16]
GREEDY = {"temperature": 0}
# The largest logprob gap to the best token at which a step of another width may pick another
# token. Over the KL texts, 122 such flips between widths 1, 4 and 8 picked a token at most 1.5
# nats below the best, always among the top 5.
TIE = 2.0
TOP = 5
SAMPLED = {"temperature": 1.0, "top_k": 64, "top_p": 0.95}


@dataclass(frozen=True)
class Server:
    url: str
    model: str

    def post[M: BaseModel](
        self, path: str, body: Mapping[str, object], response: type[M]
    ) -> M:
        r = httpx.post(f"{self.url}{path}", json=body, timeout=900)
        r.raise_for_status()
        return response.model_validate_json(r.content)

    @contextmanager
    def post_stream(
        self, path: str, body: Mapping[str, object]
    ) -> Generator[Iterator[Chunk]]:
        """The chunks of a streamed request; leaving the block early closes the connection,
        which aborts the request."""
        with httpx.stream("POST", f"{self.url}{path}", json=body, timeout=900) as r:
            r.raise_for_status()
            yield chunks(r)

    def chat(
        self,
        prompt: str | Sequence[Mapping[str, object]],
        max_tokens: int,
        **extra: object,
    ) -> list[int]:
        """Token ids of a chat completion; thinking tokens count, since they are sampled too."""
        messages = (
            [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        )
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "return_token_ids": True,
            **GREEDY,
            **extra,
        }
        return self.post("/v1/chat/completions", body, Completion).token_ids

    def complete(
        self, prompt: list[int], max_tokens: int, **extra: object
    ) -> list[int]:
        body = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "return_token_ids": True,
            **GREEDY,
            **extra,
        }
        return self.post("/v1/completions", body, Completion).token_ids

    def stream(
        self,
        prompt: list[int],
        max_tokens: int,
        stop_after: int | None = None,
        first: threading.Event | None = None,
    ) -> tuple[list[int], list[float]]:
        """Stream a raw-token greedy completion; returns its token ids and arrival times.
        stop_after closes the connection after that many tokens, which aborts the request;
        `first` is set when the first token arrives."""
        body = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "stream": True,
            "return_token_ids": True,
            **GREEDY,
        }
        ids: list[int] = []
        times: list[float] = []
        with self.post_stream("/v1/completions", body) as stream:
            for chunk in stream:
                new = chunk.choices[0].token_ids or []
                ids += new
                times.append(time.perf_counter())
                if first is not None and new:
                    first.set()
                if stop_after is not None and len(ids) >= stop_after:
                    break
        return ids, times

    def tokens(self, text: str) -> list[int]:
        """A text's token ids after Gemma's <bos>, 2."""
        body = {"model": self.model, "prompt": text, "add_special_tokens": False}
        return [2, *self.post("/tokenize", body, Tokens).tokens]

    def chat_ids(self, prompt: str) -> list[int]:
        """The token ids of a one-turn chat prompt, as the server's template builds it."""
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "add_generation_prompt": True,
        }
        return self.post("/tokenize", body, Tokens).tokens

    def top_logprobs(
        self, prompt: list[int], max_tokens: int, **extra: object
    ) -> list[dict[int, float]]:
        """A greedy completion alone: each position's TOP tokens and their logprobs."""
        body = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "logprobs": TOP,
            "return_tokens_as_token_ids": True,
            **GREEDY,
            **extra,
        }
        logprobs = self.post("/v1/completions", body, Completion).choices[0].logprobs
        assert logprobs is not None, "the response has no logprobs"
        return [
            {int(k.split(":")[1]): v for k, v in cands.items()}
            for cands in logprobs.top_logprobs
        ]

    def counter(self, name: str) -> float:
        return metrics(self.url).get(name, 0.0)


@pytest.fixture(scope="session")
def server(pytestconfig: pytest.Config) -> Server:
    return Server(
        pytestconfig.getoption("--serve-url"), pytestconfig.getoption("--serve-model")
    )


def agree(name: str, ref: list[int], got: list[int], need: int | None = None) -> bool:
    """Whether `got` repeats at least `need` tokens of `ref`, all of both by default."""
    same = next(
        (i for i, (a, b) in enumerate(zip(ref, got)) if a != b), min(len(ref), len(got))
    )
    longest = max(len(ref), len(got))
    ok = same >= (longest if need is None else need)
    label = "DIFF" if not ok else "same" if same == longest else "near-tie"
    print(f"[{label}] {name}: {same}/{len(ref)} tokens agree", flush=True)
    return ok


def near_tie(name: str, ref: list[dict[int, float]], got: list[int]) -> bool:
    """The outputs agree up to the first difference, where the batched token is among the
    reference's TOP and less than TIE below its best."""
    for i, (cands, token) in enumerate(zip(ref, got)):
        best = max(cands, key=cands.__getitem__)
        if token == best:
            continue
        gap = cands[best] - cands[token] if token in cands else float("inf")
        ok = gap < TIE
        print(
            f"[{'near-tie' if ok else 'DIFF'}] {name}: {i}/{len(ref)} tokens agree, then "
            f"{token}, {gap:.3f} nats below the best token alone",
            flush=True,
        )
        return ok
    print(f"[same] {name}: {len(got)}/{len(ref)} tokens agree", flush=True)
    return len(got) == len(ref)


def document(n_chars: int) -> str:
    """The checkpoint's model card, repeated to n_chars: a long prompt that stays the same as
    this repository changes (prompts built from the repository's own files moved its
    near-ties)."""
    text = (resolve_snapshot() / "README.md").read_text()
    return (text * (n_chars // len(text) + 1))[:n_chars]


def test_isolation(server: Server) -> None:
    requests = list(itertools.product(PROMPTS, LENGTHS))
    prompts = {p: server.chat_ids(p) for p in PROMPTS}
    alone = [server.top_logprobs(prompts[p], n) for p, n in requests]
    results = []
    for rnd in range(2):  # the second round replays every captured trace again
        with ThreadPoolExecutor(len(requests)) as pool:
            together = [
                pool.submit(server.complete, prompts[p], n) for p, n in requests
            ]
            for (p, n), a, b in zip(requests, alone, together, strict=True):
                label = f"concurrent round {rnd}: {p[:32]!r} x{n}"
                results.append(near_tie(label, a, b.result()))
    assert all(results)


def test_raw(server: Server) -> None:
    # no <bos>: flat logits, where any difference shows
    prompt = list(range(1000, 1128))
    a, b = server.complete(prompt, 96), server.complete(prompt, 96)
    assert agree("raw tokens, temperature 0, twice", a, b)


def test_arrival(server: Server) -> None:
    short = server.tokens(
        "Count from one to fifty in English words, separated by commas:"
    )
    ref = server.complete(short, 128)
    long = server.tokens(document(40000))[:8192]
    decoding = threading.Event()
    with ThreadPoolExecutor(2) as pool:
        streamed = pool.submit(server.stream, short, 128, first=decoding)
        if not decoding.wait(timeout=120):
            streamed.result(timeout=1)  # surfaces the stream's error, if it failed
            pytest.fail("the stream produced no token within 120 s")
        t0 = time.perf_counter()
        # A fresh cache_salt keeps an earlier run's blocks from serving this prompt.
        salt = f"arrival-{random.random()}"

        def arrive() -> float:
            server.complete(long, 1, cache_salt=salt)
            return time.perf_counter() - t0

        arrived = pool.submit(arrive)
        ids, times = streamed.result()
        long_ttft = arrived.result()
    gaps = sorted(b - a for a, b in itertools.pairwise(times))
    print(
        f"    stream gaps: median {gaps[len(gaps) // 2] * 1e3:.1f} ms, max "
        f"{gaps[-1] * 1e3:.0f} ms; the 8192-token request's first token after "
        f"{long_ttft:.2f} s",
        flush=True,
    )
    assert agree("stream while an 8192-token prompt arrives", ref, ids)


def test_cancel(server: Server) -> None:
    prompt = server.tokens("Write a long story about a lighthouse keeper.")
    ref = server.complete(prompt, 64)
    server.stream(prompt, 512, stop_after=1)
    wait_idle(server.url)
    assert agree("after a cancelled stream", ref, server.complete(prompt, 64))


def test_prefix(server: Server) -> None:
    doc = document(24000)
    content = f"Here is some code:\n\n{doc}\n\nSummarize what the first class does."
    turn1 = [{"role": "user", "content": content}]
    body = {"model": server.model, "messages": turn1, "max_tokens": 64, **GREEDY}
    answer = server.post("/v1/chat/completions", body, Completion).message
    turn2 = [
        *turn1,
        {"role": "assistant", "content": answer.content or ""},
        {"role": "user", "content": "Now name one function that touches the KV cache."},
    ]
    hits = "vllm:prefix_cache_hits_total"
    h0 = server.counter(hits)
    t0 = time.perf_counter()
    hit = server.chat(turn2, 48)
    t_hit = time.perf_counter() - t0
    h1 = server.counter(hits)
    t0 = time.perf_counter()
    fresh = server.chat(turn2, 48, cache_salt=f"miss-{random.random()}")
    t_fresh = time.perf_counter() - t0
    h2 = server.counter(hits)
    print(
        f"    turn 2 from the cache: {h1 - h0:.0f} prompt tokens hit, {t_hit:.2f} s; "
        f"fresh: {h2 - h1:.0f} hit, {t_fresh:.2f} s (48 tokens each)",
        flush=True,
    )
    same = agree("turn 2 from the prefix cache vs fresh", fresh, hit, need=16)
    assert h1 > h0, "the cached turn missed the prefix cache"
    assert h2 == h1, "the salted turn hit the prefix cache"
    assert same


def test_recompute(server: Server) -> None:
    prompt = server.tokens(document(24000))
    salt = f"recompute-{random.random()}"
    cold = server.top_logprobs(prompt, 48, cache_salt=salt)
    # Qwen4 keeps the states at the ends of the last four prompts, so these must be new ones
    for first in random.sample(range(1000, 50000), 4):
        server.complete([first, *prompt[:1200]], 1)
    hits = "vllm:prefix_cache_hits_total"
    before = server.counter(hits)
    again = server.top_logprobs(prompt, 48, cache_salt=salt)
    hit = server.counter(hits) - before
    print(f"    {hit:.0f} of {len(prompt)} prompt tokens hit", flush=True)
    assert hit > 0, "the repeated prompt missed the prefix cache"
    same = sum(a == b for a, b in zip(cold, again, strict=True))
    print(f"    {same}/{len(cold)} positions have equal logprobs", flush=True)
    assert again == cold, "the recompute differs from the first run"


def test_seeded(server: Server) -> None:
    a = server.chat(PROMPTS[2], 48, seed=1234, **SAMPLED)
    b = server.chat(PROMPTS[2], 48, seed=1234, **SAMPLED)
    assert agree("seeded sampling, twice", a, b)


@pytest.mark.xfail(reason="a known failure, not investigated yet (tt-models #6)")
def test_seeded_concurrent(server: Server) -> None:
    """Seeded requests draw the same tokens alone and among 15 others.

    The device sampler draws from a hash of the seed and position, so a row does not depend on
    its neighbours. A step of more rows rounds its logits a little differently, so a draw near
    the edge of two tokens can flip late in an answer: the first 16 tokens must agree."""
    requests = [(PROMPTS[i % len(PROMPTS)], 100 + i) for i in range(16)]
    alone = [server.chat(p, 48, seed=s, **SAMPLED) for p, s in requests]
    with ThreadPoolExecutor(len(requests)) as pool:
        together = [
            pool.submit(server.chat, p, 48, seed=s, **SAMPLED) for p, s in requests
        ]
        results = [
            agree(f"seed {s} among 15 others vs alone", a, b.result(), need=16)
            for (_, s), a, b in zip(requests, alone, together, strict=True)
        ]
    assert all(results)


@pytest.mark.xfail(reason="a known failure, not investigated yet (tt-models #6)")
def test_fallback(server: Server) -> None:
    """Greedy requests keep their tokens when a neighbour needs the host sampler.

    Logprobs, a repetition penalty or a top-k above the device's 64 make the whole step read
    full logits; the greedy rows then take vLLM's argmax of them, which must pick what the
    device's greedy step picks."""
    alone = [server.chat(p, 48) for p in PROMPTS]
    host = [
        {"logprobs": True, "top_logprobs": 3},
        {"repetition_penalty": 1.2},
        {"temperature": 1.0, "top_k": 200, "seed": 5},
    ]
    with ThreadPoolExecutor(len(PROMPTS) + len(host)) as pool:
        together = [pool.submit(server.chat, p, 48) for p in PROMPTS]
        for extra in host:
            pool.submit(server.chat, PROMPTS[0], 96, **extra)
        results = [
            agree(f"greedy {p[:32]!r} next to host-sampled requests", a, b.result(), 16)
            for p, a, b in zip(PROMPTS, alone, together, strict=True)
        ]
    assert all(results)


@pytest.mark.small_pool
def test_preempt(server: Server) -> None:
    """Start the server with a pool too small for four of these requests:

        just serve-gemma4 google/gemma-4-26B-A4B-it --max-model-len 4096 \
            --additional-config.tenstorrent.kv_pool_gib 0.2

    vLLM admits a request only when its prompt fits, so the four short prompts start together
    and run out of KV pages as they grow: at 1,560 tokens each needs about 98 pages (13 global,
    17 per sliding group), against the 313 that 0.2 GiB holds. vLLM then preempts the newest
    request and later recomputes it from its prompt and the tokens it had. Listing numbers has
    a clear next token at every step, so batch numerics do not flip it and the outputs must
    agree."""
    starts = [1, 5000, 20000, 70000]
    prompts = [
        f"Write every integer from {n} to {n + 700} on its own line. Do not write "
        "code; output only the numbers."
        for n in starts
    ]
    salts = [f"preempt-{random.random()}" for _ in prompts]  # no hits between the runs
    run = {"chat_template_kwargs": {"enable_thinking": False}}
    alone = [
        server.chat(p, 1536, cache_salt=s, **run)
        for p, s in zip(prompts, salts, strict=True)
    ]
    short = [n for n, a in zip(starts, alone, strict=True) if len(a) < 1536]
    # each request must outlive the page shortage to cover the resume
    assert not short, f"the lists from {short} ended early; pick other start values"
    before = server.counter("vllm:num_preemptions_total")
    with ThreadPoolExecutor(len(prompts)) as pool:
        together = [
            pool.submit(server.chat, p, 1536, cache_salt=s + "-b", **run)
            for p, s in zip(prompts, salts, strict=True)
        ]
        results = [
            agree(f"numbers from {n} with preemption vs alone", a, b.result())
            for n, a, b in zip(starts, alone, together, strict=True)
        ]
    preempted = server.counter("vllm:num_preemptions_total") - before
    print(f"    {preempted:.0f} preemptions during the concurrent run", flush=True)
    assert preempted > 0, (
        "no request was preempted; start the server with a smaller pool"
    )
    assert all(results)


def tool(name: str, description: str) -> dict[str, object]:
    city = {"type": "object", "properties": {"city": {"type": "string"}}}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": city | {"required": ["city"]},
        },
    }


TOOLS = [
    tool("get_weather", "Current weather for a city."),
    tool("get_time", "Current local time in a city."),
]
NAMED = {"type": "function", "function": {"name": "get_time"}}


def streamed_tool_names(server: Server, body: Mapping[str, object]) -> list[str]:
    """Collect tool deltas and check that each call has object arguments."""
    calls: dict[int, tuple[str, list[str]]] = {}
    with server.post_stream("/v1/chat/completions", {**body, "stream": True}) as stream:
        for chunk in stream:
            for choice in chunk.choices:
                for call in (choice.delta and choice.delta.tool_calls) or []:
                    name, args = calls.get(call.index, ("", []))
                    args.append((call.function and call.function.arguments) or "")
                    calls[call.index] = (call.name or name, args)
    for name, args in calls.values():
        assert name, "a streamed tool call has no name"
        assert isinstance(json.loads("".join(args)), dict), f"{name}: arguments"
    return [name for name, _ in calls.values()]


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize(
    ("prompt", "choice", "want"),
    [  # want: the allowed calls, empty for a text answer
        ("What's the weather in Taipei?", "auto", {"get_weather"}),
        ("Hi there, how are you?", "auto", set()),
        ("Hi there, how are you?", "required", {"get_weather", "get_time"}),
        ("What's the weather in Taipei?", NAMED, {"get_time"}),
    ],
    ids=["auto", "auto-text", "required", "named"],
)
def test_tools(
    server: Server, prompt: str, choice: object, want: set[str], thinking: bool
) -> None:
    """Tool calls through vLLM's gemma4 parser; see the module docstring."""
    body = {
        "model": server.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        **GREEDY,
        "tools": TOOLS,
        "tool_choice": choice,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    response = server.post("/v1/chat/completions", body, Completion)
    message, finish = response.message, response.choices[0].finish_reason
    names = [c.name for c in message.tool_calls]
    print(f"    {names or repr((message.content or '')[:60])} ({finish})", flush=True)
    if not want:
        assert not names
        assert message.content
        return
    assert names
    assert set(names) <= want
    assert all(c.has_object_arguments for c in message.tool_calls)
    if choice == NAMED:
        assert len(names) == 1
        # OpenAI (and vLLM) finish a forced named call with "stop"
        assert finish in {"stop", "tool_calls"}
    else:
        assert finish == "tool_calls"
    if not thinking and choice != "auto":
        streamed = streamed_tool_names(server, body)
        assert streamed
        assert set(streamed) <= want
        assert choice != NAMED or len(streamed) == 1

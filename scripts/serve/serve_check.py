"""Request lifecycle checks against a running server: outputs must not depend on
what else the server is doing.

    pixi run python scripts/serve/serve_check.py [--url http://127.0.0.1:8000] \\
        [--model qwen4] [check ...]

Needs a running `just serve-gemma4`, or another server with `--model`. Every check but tools compares greedy token ids
with the same request run alone:

- isolation: sixteen chat prompts at once (four prompts, each stopping at four
  lengths), so decode replays every active row count up to 16 while the others are
  mid-sequence and rows share experts. Steps of different widths round differently,
  so a request may take another branch at a near-tie. The reference runs each alone
  with its top-5 logprobs; a batched request passes if it agrees up to its first
  difference, where its token is among the reference's top 5 and less than TIE below
  the best. It catches another request's state only where that moves a token by more
  than TIE;
- raw: a raw token prompt (no <bos>, flat logits, the investigation's failing
  case), with temperature 0 set explicitly;
- arrival: an 8K-token prompt arrives while a stream decodes; reports the
  stream's longest gap between tokens;
- cancel: a stream closed after its first token, then a request in its place;
- prefix: a second chat turn that extends the first, with the prefix cache and
  with a cache_salt that misses it; reports TTFT and the agreeing tokens;
- seeded: a sampled request with a seed, twice;
- preempt (not in the default set): four requests that outgrow a small KV pool
  together, so vLLM preempts and resumes some; needs the server started with a
  small pool, see check_preempt;
- tools: tool_choice auto, required and named, with and without thinking: a
  required or named choice must return a call (the named one) even for a
  prompt that needs no tool, and auto must still answer such a prompt in text.
  Also checks streamed forced calls. Use the Python frontend for enforcement
  through the Gemma 4 structural tag (vllm-project/vllm#53363).

The prefix check compares a cache hit with a fresh prefill: the hit reads BFP8
K/V from the cache where the fresh prefill used BF16 rows, so a near-tie can
flip a late token. It fails only if the first 16 tokens differ.
"""

import argparse
import itertools
import json
import random
import sys
import threading
import time
from collections.abc import Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import httpx
from api import Chunk, chunks, counters

from tt_models.models.gemma4.checkpoint import resolve_snapshot

MODEL = "gemma4"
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


def post(url: str, path: str, body: Mapping[str, object]):
    r = httpx.post(f"{url}{path}", json=body, timeout=900)
    r.raise_for_status()
    return r.json()


@contextmanager
def post_stream(
    url: str, path: str, body: Mapping[str, object]
) -> Generator[Iterator[Chunk]]:
    """The chunks of a streamed request; leaving the block early closes the connection,
    which aborts the request."""
    with httpx.stream("POST", f"{url}{path}", json=body, timeout=900) as r:
        r.raise_for_status()
        yield chunks(r)


def chat(
    url: str,
    prompt: str | Sequence[Mapping[str, object]],
    max_tokens: int,
    **extra: object,
) -> list[int]:
    """Token ids of a chat completion; thinking tokens count, since they are sampled
    too.
    """
    messages = (
        [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    )
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "return_token_ids": True,
        **GREEDY,
        **extra,
    }
    return post(url, "/v1/chat/completions", body)["choices"][0]["token_ids"]


def complete(
    url: str, prompt: list[int], max_tokens: int, **extra: object
) -> list[int]:
    body = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "return_token_ids": True,
        **GREEDY,
        **extra,
    }
    return post(url, "/v1/completions", body)["choices"][0]["token_ids"]


def metric(url: str, name: str) -> float:
    """A vLLM counter from /metrics, summed over its labels."""
    r = httpx.get(f"{url}/metrics", timeout=30)
    r.raise_for_status()
    return counters(r.text).get(name, 0.0)


def idle(url: str, timeout: float = 30) -> None:
    """Wait until the engine has no request, such as after a stream was cancelled."""
    deadline = time.monotonic() + timeout
    while metric(url, "vllm:num_requests_running") + metric(
        url, "vllm:num_requests_waiting"
    ):
        if time.monotonic() > deadline:
            raise TimeoutError(f"the engine still had requests after {timeout:.0f} s")
        time.sleep(0.05)


def prefix_hits(url: str) -> float:
    """Prompt tokens served from the prefix cache so far."""
    return metric(url, "vllm:prefix_cache_hits_total")


def stream(
    url: str,
    prompt: list[int],
    max_tokens: int,
    stop_after: int | None = None,
    first: threading.Event | None = None,
) -> tuple[list[int], list[float]]:
    """Stream a raw-token greedy completion; returns its token ids and arrival times.
    stop_after closes the connection after that many tokens, which aborts the request.
    first, a threading.Event, is set when the first token arrives."""
    body = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        "return_token_ids": True,
        **GREEDY,
    }
    ids: list[int] = []
    times: list[float] = []
    with post_stream(url, "/v1/completions", body) as stream:
        for chunk in stream:
            new = chunk.choices[0].token_ids or []
            ids += new
            times.append(time.perf_counter())
            if first is not None and new:
                first.set()
            if stop_after is not None and len(ids) >= stop_after:
                break
    return ids, times


def compare(name: str, ref: list[int], got: list[int], need: int | None = None) -> bool:
    agree = next(
        (i for i, (a, b) in enumerate(zip(ref, got)) if a != b), min(len(ref), len(got))
    )
    ok = agree >= (need if need is not None else max(len(ref), len(got)))
    label = (
        "DIFF" if not ok else "same" if agree == max(len(ref), len(got)) else "near-tie"
    )
    print(f"[{label}] {name}: {agree}/{len(ref)} tokens agree", flush=True)
    return ok


def tokens(url: str, text: str, *, bos: bool) -> list[int]:
    ids = post(
        url, "/tokenize", {"model": MODEL, "prompt": text, "add_special_tokens": False}
    )["tokens"]
    return ([2] if bos else []) + ids  # 2 is Gemma's <bos>


def document(n_chars: int) -> str:
    """The checkpoint's model card, repeated to n_chars: a long prompt that stays the
    same as this
    repository changes (prompts built from the repository's own files moved its
    near-ties).
    """
    text = (resolve_snapshot() / "README.md").read_text()
    return (text * (n_chars // len(text) + 1))[:n_chars]


def chat_ids(url: str, prompt: str) -> list[int]:
    """The token ids of a one-turn chat prompt, as the server's template builds it."""
    return post(
        url,
        "/tokenize",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "add_generation_prompt": True,
        },
    )["tokens"]


def top_logprobs(
    url: str, prompt: list[int], max_tokens: int
) -> list[dict[int, float]]:
    """A greedy completion alone: each position's TOP tokens and their logprobs."""
    body = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "logprobs": TOP,
        "return_tokens_as_token_ids": True,
        **GREEDY,
    }
    choice = post(url, "/v1/completions", body)["choices"][0]
    return [
        {int(k.split(":")[1]): v for k, v in cands.items()}
        for cands in choice["logprobs"]["top_logprobs"]
    ]


def near_tie(name: str, ref: list[dict[int, float]], got: list[int]) -> bool:
    """The outputs agree up to the first difference, where the batched token is among the
    reference's TOP and less than TIE below its best.
    """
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


def check_isolation(url: str):
    requests = list(itertools.product(PROMPTS, LENGTHS))
    prompts = {p: chat_ids(url, p) for p in PROMPTS}
    alone = [top_logprobs(url, prompts[p], n) for p, n in requests]
    ok = True
    for rnd in range(2):  # the second round replays every captured trace again
        with ThreadPoolExecutor(len(requests)) as pool:
            together = list(
                pool.map(lambda r: complete(url, prompts[r[0]], r[1]), requests)
            )
        for (p, n), a, b in zip(requests, alone, together, strict=True):
            ok &= near_tie(f"concurrent round {rnd}: {p[:32]!r} x{n}", a, b)
    return ok


def check_raw(url: str):
    prompt = list(
        range(1000, 1128)
    )  # no <bos>: flat logits, where any difference shows
    a, b = complete(url, prompt, 96), complete(url, prompt, 96)
    return compare("raw tokens, temperature 0, twice", a, b)


def check_arrival(url: str):
    short = tokens(
        url, "Count from one to fifty in English words, separated by commas:", bos=True
    )
    ref = complete(url, short, 128)
    long = tokens(url, document(40000), bos=True)[:8192]
    decoding = threading.Event()
    with ThreadPoolExecutor(2) as pool:
        streamed = pool.submit(stream, url, short, 128, first=decoding)
        if not decoding.wait(timeout=120):
            streamed.result(timeout=1)  # surfaces the stream's error, if it failed
            raise TimeoutError("the stream produced no token within 120 s")
        t0 = time.perf_counter()
        # A fresh cache_salt keeps an earlier run's blocks from serving this prompt.
        arrived = pool.submit(
            lambda: (
                complete(url, long, 1, cache_salt=f"arrival-{random.random()}"),
                time.perf_counter() - t0,
            )[1]
        )
        ids, times = streamed.result()
        long_ttft = arrived.result()
    gaps = [b - a for a, b in itertools.pairwise(times)]
    print(
        f"    stream gaps: median {sorted(gaps)[len(gaps) // 2] * 1e3:.1f} ms, max "
        f"{max(gaps) * 1e3:.0f} ms;"
        f" the 8192-token request's first token after {long_ttft:.2f} s",
        flush=True,
    )
    return compare("stream while an 8192-token prompt arrives", ref, ids)


def check_cancel(url: str):
    prompt = tokens(url, "Write a long story about a lighthouse keeper.", bos=True)
    ref = complete(url, prompt, 64)
    stream(url, prompt, 512, stop_after=1)
    idle(url)
    return compare("after a cancelled stream", ref, complete(url, prompt, 64))


def check_prefix(url: str):
    doc = document(24000)
    turn1 = [
        {
            "role": "user",
            (
                "content"
            ): f"Here is some code:\n\n{doc}\n\nSummarize what the first class does.",
        }
    ]
    answer = post(
        url,
        "/v1/chat/completions",
        {"model": MODEL, "messages": turn1, "max_tokens": 64, **GREEDY},
    )["choices"][0]["message"]
    turn2 = [
        *turn1,
        {"role": "assistant", "content": answer.get("content") or ""},
        {"role": "user", "content": "Now name one function that touches the KV cache."},
    ]
    h0 = prefix_hits(url)
    t0 = time.perf_counter()
    hit = chat(url, turn2, 48)
    t_hit = time.perf_counter() - t0
    h1 = prefix_hits(url)
    t0 = time.perf_counter()
    fresh = chat(url, turn2, 48, cache_salt=f"miss-{random.random()}")
    t_fresh = time.perf_counter() - t0
    h2 = prefix_hits(url)
    print(
        f"    turn 2 from the cache: {h1 - h0:.0f} prompt tokens hit, {t_hit:.2f} s; "
        f"fresh: {h2 - h1:.0f} hit, {t_fresh:.2f} s (48 tokens each)",
        flush=True,
    )
    ok = h1 - h0 > 0 and h2 == h1
    if not ok:
        print(
            "[DIFF] the cached turn missed the prefix cache, or the salted turn hit it",
            flush=True,
        )
    return compare("turn 2 from the prefix cache vs fresh", fresh, hit, need=16) and ok


def check_seeded(url: str):
    sampled = {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "seed": 1234}
    a = chat(url, PROMPTS[2], 48, **sampled)
    b = chat(url, PROMPTS[2], 48, **sampled)
    return compare("seeded sampling, twice", a, b)


def check_seeded_concurrent(url: str):
    """Seeded requests draw the same tokens alone and among 15 others.

    The device sampler draws from a hash of the seed and position, so a row does
    not depend on its neighbours. A step of more rows rounds its logits a little
    differently, so a draw near the edge of two tokens can flip late in an
    answer: the first 16 tokens must agree."""
    sampled = {"temperature": 1.0, "top_k": 64, "top_p": 0.95}
    requests = [(PROMPTS[i % len(PROMPTS)], 100 + i) for i in range(16)]
    alone = [chat(url, p, 48, seed=s, **sampled) for p, s in requests]

    def together_one(request: tuple[str, int]) -> list[int]:
        return chat(url, request[0], 48, seed=request[1], **sampled)

    with ThreadPoolExecutor(len(requests)) as pool:
        together = list(pool.map(together_one, requests))
    ok = True
    for (_, s), a, b in zip(requests, alone, together):
        ok &= compare(f"seed {s} among 15 others vs alone", a, b, need=16)
    return ok


def check_fallback(url: str):
    """Greedy requests keep their tokens when a neighbour needs the host sampler.

    Logprobs, a repetition penalty or a top-k above the device's 64 make the whole
    step read full logits; the greedy rows then take vLLM's argmax of them, which
    must pick what the device's greedy step picks."""
    greedy = [(p, 48) for p in PROMPTS]
    alone = [chat(url, p, n) for p, n in greedy]
    host = [
        {"logprobs": True, "top_logprobs": 3},
        {"repetition_penalty": 1.2},
        {"temperature": 1.0, "top_k": 200, "seed": 5},
    ]

    def run(i: int) -> list[int]:
        if i < len(greedy):
            return chat(url, *greedy[i])
        return chat(url, PROMPTS[0], 96, **host[i - len(greedy)])

    with ThreadPoolExecutor(len(greedy) + len(host)) as pool:
        together = list(pool.map(run, range(len(greedy) + len(host))))
    ok = True
    for (p, _), a, b in zip(greedy, alone, together):
        ok &= compare(f"greedy {p[:32]!r} next to host-sampled requests", a, b, need=16)
    return ok


def check_preempt(url: str):
    """Start the server with a pool too small for four of these requests:

        just serve-gemma4 google/gemma-4-26B-A4B-it --max-model-len 4096 \
            --additional-config.tenstorrent.kv_pool_gib 0.2

    vLLM admits a request only when its prompt fits, so the four short prompts
    start together and run out of KV pages as they grow: at 1,560 tokens each
    needs about 98 pages (13 global, 17 per sliding group), against the 313 that
    0.2 GiB holds. vLLM then preempts the newest request and later recomputes it
    from its prompt and the tokens it had. Listing numbers has a clear next token
    at every step, so batch numerics do not flip it and the outputs must agree."""
    starts = [1, 5000, 20000, 70000]
    prompts = [
        f"Write every integer from {n} to {n + 700} on its own line. Do not write "
        "code; output only the numbers."
        for n in starts
    ]
    salts = [
        f"preempt-{random.random()}" for _ in prompts
    ]  # no prefix hits between the runs
    run = {"chat_template_kwargs": {"enable_thinking": False}}
    alone = [chat(url, p, 1536, cache_salt=s, **run) for p, s in zip(prompts, salts)]
    short = [n for n, a in zip(starts, alone) if len(a) < 1536]
    if short:  # each request must outlive the page shortage to cover the resume
        print(
            f"[DIFF] the lists from {short} ended early; pick other start values",
            flush=True,
        )
    before = metric(url, "vllm:num_preemptions_total")

    def replay(prompt: str, salt: str) -> list[int]:
        return chat(url, prompt, 1536, cache_salt=salt + "-b", **run)

    with ThreadPoolExecutor(len(prompts)) as pool:
        together = list(pool.map(replay, prompts, salts))
    preempted = metric(url, "vllm:num_preemptions_total") - before
    print(f"    {preempted:.0f} preemptions during the concurrent run", flush=True)
    ok = preempted > 0 and not short
    if not preempted:
        print(
            "[DIFF] no request was preempted; start the server with a smaller pool",
            flush=True,
        )
    for n, a, b in zip(starts, alone, together):
        ok &= compare(f"numbers from {n} with preemption vs alone", a, b)
    return ok


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
CLOCK = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Current local time in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def streamed_tool_names(url: str, body: Mapping[str, object]) -> list[str]:
    """Collect tool deltas and verify that each call has object arguments."""
    calls: dict[int, tuple[str, list[str]]] = {}
    with post_stream(url, "/v1/chat/completions", {**body, "stream": True}) as stream:
        for chunk in stream:
            for choice in chunk.choices:
                for call in (choice.delta and choice.delta.tool_calls) or []:
                    function = call.function
                    name, args = calls.get(call.index, ("", []))
                    args.append((function and function.arguments) or "")
                    calls[call.index] = ((function and function.name) or name, args)
    names = []
    for name, args in calls.values():
        if not name or not isinstance(json.loads("".join(args)), dict):
            raise ValueError("invalid streamed tool call")
        names.append(name)
    return names


def check_tools(url: str):
    """Tool calls through vLLM's gemma4 parser; see the module docstring."""
    tools = [WEATHER, CLOCK]
    named = {"type": "function", "function": {"name": "get_time"}}
    cases = [  # (prompt, tool_choice, expected call or None for a text answer)
        ("What's the weather in Taipei?", "auto", "get_weather"),
        ("Hi there, how are you?", "auto", None),
        ("Hi there, how are you?", "required", {"get_weather", "get_time"}),
        ("What's the weather in Taipei?", named, "get_time"),
    ]
    ok = True
    for thinking in (False, True):
        for prompt, choice, want in cases:
            body = {
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1024,
                **GREEDY,
                "tools": tools,
                "tool_choice": choice,
                "chat_template_kwargs": {"enable_thinking": thinking},
            }
            choice0 = post(url, "/v1/chat/completions", body)["choices"][0]
            calls = choice0["message"].get("tool_calls") or []
            names = [c["function"]["name"] for c in calls]
            args_ok = all(
                isinstance(json.loads(c["function"]["arguments"]), dict) for c in calls
            )
            if want is None:
                good = not calls and bool(choice0["message"].get("content"))
            else:
                if isinstance(choice, str):
                    good = bool(names) and set(names) <= (
                        {want} if isinstance(want, str) else want
                    )
                else:  # a named choice allows exactly one call, to that tool
                    good = names == [want]
                good &= args_ok
                # OpenAI (and vLLM) finish a forced named call with "stop"
                good &= choice0["finish_reason"] in (
                    ("tool_calls",)
                    if isinstance(choice, str)
                    else ("stop", "tool_calls")
                )
            label = choice if isinstance(choice, str) else "named get_time"
            print(
                f"[{'OK' if good else 'DIFF'}] {label}, thinking "
                f"{'on' if thinking else 'off'}: "
                f"{names or repr((choice0['message'].get('content') or '')[:60])} "
                f"({choice0['finish_reason']})",
                flush=True,
            )
            ok &= good
            if not thinking and choice != "auto":
                streamed = streamed_tool_names(url, body)
                good = bool(streamed) and (
                    set(streamed) <= want
                    if isinstance(want, set)
                    else streamed == [want]
                )
                print(
                    f"[{'OK' if good else 'DIFF'}] streamed {label}: {streamed}",
                    flush=True,
                )
                ok &= good
    return ok


CHECKS = {
    "isolation": check_isolation,
    "raw": check_raw,
    "arrival": check_arrival,
    "cancel": check_cancel,
    "prefix": check_prefix,
    "seeded": check_seeded,
    "seeded_concurrent": check_seeded_concurrent,
    "fallback": check_fallback,
    "tools": check_tools,
}
EXTRA_CHECKS = {"preempt": check_preempt}


def main():
    global MODEL  # noqa: PLW0603 - every check reads it
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=MODEL, help="the served model name")
    ap.add_argument(
        "checks",
        nargs="*",
        help=f"any of {', '.join(CHECKS | EXTRA_CHECKS)} (default: "
        f"{', '.join(CHECKS)})",
    )
    args = ap.parse_args()
    MODEL = args.model
    known = CHECKS | EXTRA_CHECKS
    unknown = set(args.checks) - set(known)
    if unknown:
        ap.error(f"unknown checks: {', '.join(sorted(unknown))}")
    failed = [name for name in args.checks or CHECKS if not known[name](args.url)]
    print("PASS" if not failed else f"FAIL: {', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

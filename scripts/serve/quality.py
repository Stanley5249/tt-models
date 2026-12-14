"""Quality benchmark of a running Qwen4 server: long-context retrieval, math with thinking, coding
and tool calls, scored automatically, in about 10 minutes at the default sizes.

    pixi run python scripts/serve/quality.py --out FILE [--url http://127.0.0.1:8000] \\
        [--lengths 32768 114688] [--seeds 0 1 2] [--math 24] [--only retrieval math coding tools]

- retrieval: a novel's text of each length with 48 facts ("The vault code of the amber falcon is
  402913.") at spread depths, whose keys share their words with each other, and six chains of five
  variable assignments, then one conversation that asks for each code and each chain's last value
  in its own turn. Later turns continue the conversation, so the server prefills the text once.
  Greedy, thinking off; a fresh text, fact and position set per seed;
- math: the first `--math` MATH-500 level-5 problems with an integer answer, with thinking, sampled
  at the checkpoint's defaults (temperature 1, top-k 20, top-p 0.95) with each seed, scored on the
  last number;
- coding: ten Python functions from a docstring, each run against its unit tests in a subprocess;
- tools: a weather and a clock tool, with prompts that need one, both or none of them.

Coding and tools are greedy.

The texts download once to `cache/texts/`. Each seed's results are kept, so that two servers
compare per seed and as a mean.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import httpx
from api import Completion

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from api import Message, Usage
    from serve.schemas import Passed, Quality, RetrievalRun, Seed
    from tokenizers import Tokenizer

    type Ask = Callable[..., Awaitable[tuple[Message, Usage, float]]]


TEXTS = {
    "moby": "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",
    "pride": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
    "monte": "https://www.gutenberg.org/cache/epub/1184/pg1184.txt",
}
MATH500 = (
    "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
)
CACHE = Path("cache/texts")
ADJECTIVES = "amber azure crimson golden ivory jade scarlet silver violet copper"
ANIMALS = "falcon otter badger heron lynx marten raven salmon tiger walrus"
NAMES = [
    "ALPHA",
    "BRAVO",
    "DELTA",
    "ECHO",
    "FOXTROT",
    "KILO",
    "LIMA",
    "OSCAR",
    "SIERRA",
    "TANGO",
]
FACTS = 48  # of the 100 adjective-animal keys
CHAINS = 6
CHAIN = 5  # assignments per chain
MODEL = "qwen4"

CODING = [
    (
        (
            "def is_palindrome(s: str) -> bool:\n"
            '    """True if s reads the same backwards, ignoring case and non-alphanumerics."""'
        ),
        [
            "assert is_palindrome('A man, a plan, a canal: Panama')",
            "assert not is_palindrome('race a car')",
            "assert is_palindrome('')",
        ],
    ),
    (
        (
            "def merge_intervals(xs: list[list[int]]) -> list[list[int]]:\n"
            '    """Merge overlapping closed intervals; return them sorted by start."""'
        ),
        [
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]",
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]",
            "assert merge_intervals([]) == []",
        ],
    ),
    (
        'def roman(n: int) -> str:\n    """The Roman numeral of 1 <= n <= 3999."""',
        [
            "assert roman(1994) == 'MCMXCIV'",
            "assert roman(3999) == 'MMMCMXCIX'",
            "assert roman(4) == 'IV'",
        ],
    ),
    (
        (
            "def lis(xs: list[int]) -> int:\n"
            '    """The length of the longest strictly increasing subsequence."""'
        ),
        [
            "assert lis([10,9,2,5,3,7,101,18]) == 4",
            "assert lis([0,1,0,3,2,3]) == 4",
            "assert lis([7,7,7]) == 1",
            "assert lis([]) == 0",
        ],
    ),
    (
        (
            "def word_freq(text: str, k: int) -> list[str]:\n"
            '    """The k most frequent lowercase words, ties broken alphabetically."""'
        ),
        [
            "assert word_freq('the cat the dog the cat', 2) == ['the', 'cat']",
            "assert word_freq('b a c a b', 3) == ['a', 'b', 'c']",
        ],
    ),
    (
        (
            "def balanced(s: str) -> bool:\n"
            '    """True if the brackets ()[]{} in s are balanced; other characters are ignored."""'
        ),
        [
            "assert balanced('a(b[c]{d}e)f')",
            "assert not balanced('(]')",
            "assert not balanced('((')",
            "assert balanced('')",
        ],
    ),
    (
        (
            "def rotate(m: list[list[int]]) -> list[list[int]]:\n"
            '    """The square matrix m rotated 90 degrees clockwise, as a new matrix."""'
        ),
        [
            "assert rotate([[1,2],[3,4]]) == [[3,1],[4,2]]",
            "assert rotate([[1]]) == [[1]]",
        ],
    ),
    (
        (
            "def edit_distance(a: str, b: str) -> int:\n"
            '    """The Levenshtein distance between a and b."""'
        ),
        [
            "assert edit_distance('kitten', 'sitting') == 3",
            "assert edit_distance('', 'abc') == 3",
            "assert edit_distance('flaw', 'lawn') == 2",
        ],
    ),
    (
        (
            "def primes_below(n: int) -> list[int]:\n"
            '    """All primes p < n, ascending."""'
        ),
        [
            "assert primes_below(20) == [2,3,5,7,11,13,17,19]",
            "assert primes_below(2) == []",
        ],
    ),
    (
        (
            "def flatten(d: dict, sep: str = '.') -> dict:\n"
            '    """Flatten nested dicts: {"a": {"b": 1}} -> {"a.b": 1}. Non-dict values are leaves."""'
        ),
        [
            "assert flatten({'a': {'b': 1, 'c': {'d': 2}}, 'e': 3}) == {'a.b': 1, 'a.c.d': 2, 'e': 3}",
            "assert flatten({}) == {}",
            "assert flatten({'x': {'y': 1}}, '/') == {'x/y': 1}",
        ],
    ),
]

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather of a city.",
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
        "description": "Current local time in a time zone, such as Asia/Taipei.",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {"type": "string"}},
            "required": ["timezone"],
        },
    },
}
TOOLS = [  # (prompt, the set of tools it must call; empty: a text answer)
    ("What's the weather in Taipei right now?", {"get_weather"}),
    ("What time is it in Tokyo? Use the timezone Asia/Tokyo.", {"get_time"}),
    (
        "I need both the weather in Paris and the local time there.",
        {"get_weather", "get_time"},
    ),
    ("Explain in one sentence what a hash map is.", set()),
    ("Is it raining in London?", {"get_weather"}),
    ("Write a haiku about autumn.", set()),
]


class Answer(TypedDict):
    depth: float
    chain: bool
    ok: bool
    seconds: float


async def chat(
    client: httpx.AsyncClient,
    url: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    thinking: bool,
    sampling: dict[str, float] | None = None,
    tools: list[dict[str, object]] | None = None,
):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    body |= sampling or {"temperature": 0}
    if tools:
        body |= {"tools": tools, "tool_choice": "auto"}
    t0 = time.perf_counter()
    r = await client.post(url + "/v1/chat/completions", json=body)
    r.raise_for_status()
    d = Completion.model_validate_json(r.content)
    return d.message, d.usage, time.perf_counter() - t0


def code_of(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    return max(blocks, key=len) if blocks else text


def run_tests(code: str, tests: list[str]) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + "\n".join(tests) + "\n")
    try:
        r = subprocess.run(  # noqa: S603 - runs the model's code on purpose
            [sys.executable, "-I", f.name],
            check=False,
            capture_output=True,
            timeout=20,
        )
    except subprocess.TimeoutExpired:
        return False
    finally:
        Path(f.name).unlink()
    return r.returncode == 0


def last_number(text: str) -> float | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


async def coding(ask: Ask) -> Passed:
    async def one_code(sig: str, tests: list[str]):
        prompt = (
            "Implement this Python function. Reply with one ```python block holding the "
            f"complete function and any imports.\n\n{sig}\n"
        )
        msg, _, _ = await ask([{"role": "user", "content": prompt}], 2048, False)
        return run_tests(code_of(msg.content or ""), tests)

    got = await asyncio.gather(*(one_code(s, t) for s, t in CODING))
    return {"passed": sum(got), "of": len(got)}


async def tools(ask: Ask) -> Passed:
    async def one_tool(prompt: str, want: set[str]):
        msg, _, _ = await ask(
            [{"role": "user", "content": prompt}],
            1024,
            False,
            tools=[WEATHER, CLOCK],
        )
        names = {c.name for c in msg.tool_calls}
        if not want:
            return not names and bool(msg.content)
        return names == want and all(c.has_object_arguments for c in msg.tool_calls)

    got = await asyncio.gather(*(one_tool(p, w) for p, w in TOOLS))
    return {"passed": sum(got), "of": len(got)}


def fetch(name: str, url: str) -> str:
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        r = httpx.get(url, timeout=60, follow_redirects=True)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path.read_text(encoding="utf-8", errors="ignore")


def novel_text() -> str:
    """The three novels without their Project Gutenberg front and back matter."""
    parts = []
    for name, url in TEXTS.items():
        text = fetch(name + ".txt", url)
        start = text.find("*** START OF")
        end = text.find("*** END OF")
        text = text[text.find("\n", start) + 1 : end if end > 0 else None]
        parts.append(text.strip())
    return "\n\n".join(parts)


def tokenizer():
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    root = Path(
        snapshot_download(
            "Qwen/Qwen4-35B-A3B",
            revision="e45bb9529f2e6c3f4c2c91984926a3e1619f296d",
            local_files_only=True,
        )
    )
    return Tokenizer.from_file(str(root / "tokenizer-compat/tokenizer.json"))


def retrieval_case(text: str, tok: Tokenizer, length: int, seed: int):
    """A document of about `length` tokens with facts and chains, and the questions with their
    answers."""
    rng = random.Random(seed * 1_000_003 + length)
    # whole paragraphs from a random start, cut to the token budget left after the insertions
    paras = [p for p in text.split("\n\n") if p.strip()]
    start = rng.randrange(len(paras))
    paras = paras[start:] + paras[:start]
    budget = length - 3000  # the insertions and the questions
    body: list[str] = []
    used = 0
    for p in paras:
        n = len(tok.encode(p).ids) + 1
        if used + n > budget:
            break
        body.append(p)
        used += n
    keys = rng.sample(
        [(a, b) for a in ADJECTIVES.split() for b in ANIMALS.split()], FACTS
    )
    inserts: list[tuple[float, str]] = []
    questions: list[tuple[str, str, float]] = []
    for i, (adj, animal) in enumerate(keys):
        code = rng.randrange(100000, 999999)
        depth = (i + rng.random()) / FACTS
        inserts.append((depth, f"The vault code of the {adj} {animal} is {code}."))
        questions.append(
            (f"What is the vault code of the {adj} {animal}?", str(code), depth)
        )
    for name in rng.sample(NAMES, CHAINS):
        value = rng.randrange(10000, 99999)
        depths = sorted(rng.random() * 0.9 for _ in range(CHAIN))
        inserts.append((depths[0], f"Let {name}1 = {value}."))
        inserts += [
            (depths[j], f"Let {name}{j + 1} = {name}{j}.") for j in range(1, CHAIN)
        ]
        questions.append(
            (
                f"Following the Let statements in the text, what number is {name}{CHAIN}?",
                str(value),
                depths[0],
            )
        )
    order = sorted(range(len(inserts)), key=lambda k: inserts[k][0])
    doc: list[str] = []
    at = 0
    for k in order:
        depth, sentence = inserts[k]
        cut = int(depth * len(body))
        doc += body[at:cut]
        doc.append(sentence)
        at = cut
    doc += body[at:]
    rng.shuffle(questions)
    return "\n\n".join(doc), questions


async def retrieval(
    client: httpx.AsyncClient, url: str, tok: Tokenizer, length: int, seed: int
) -> RetrievalRun:
    doc, questions = retrieval_case(novel_text(), tok, length, seed)
    head = f"{doc}\n\nAnswer my questions about the text above. Reply with the number only.\n\n"
    messages: list[dict[str, str]] = []
    rows: list[Answer] = []
    prompt_tokens = 0
    for i, (q, want, depth) in enumerate(questions):
        messages.append({"role": "user", "content": (head if i == 0 else "") + q})
        msg, usage, dt = await chat(client, url, messages, 24, False)
        reply = (msg.content or "").strip()
        messages.append({"role": "assistant", "content": reply})
        rows.append(
            {
                "depth": round(depth, 3),
                "chain": "Let" in q,
                "ok": want in re.findall(r"\d+", reply),
                "seconds": round(dt, 2),
            }
        )
        if i == 0:
            prompt_tokens = usage.prompt_tokens
    return {
        "length": length,
        "seed": seed,
        "prompt_tokens": prompt_tokens,
        "first_s": rows[0]["seconds"],
        "turn_s": round(statistics.median(r["seconds"] for r in rows[1:]), 2),
        "facts": sum(r["ok"] for r in rows if not r["chain"]),
        "chains": sum(r["ok"] for r in rows if r["chain"]),
        "missed_depths": [r["depth"] for r in rows if not r["ok"]],
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--lengths", type=int, nargs="*", default=[32768, 114688])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--math", type=int, default=24)
    ap.add_argument(
        "--only", nargs="*", default=["retrieval", "math", "coding", "tools"]
    )
    args = ap.parse_args()
    gate = asyncio.Semaphore(4)
    result: Quality = {}
    t_all = time.perf_counter()
    async with httpx.AsyncClient(timeout=3600) as client:

        async def ask(
            messages: list[dict[str, str]],
            max_tokens: int,
            thinking: bool,
            sampling: dict[str, float] | None = None,
            tools: list[dict[str, object]] | None = None,
        ):
            async with gate:
                return await chat(
                    client, args.url, messages, max_tokens, thinking, sampling, tools
                )

        if "retrieval" in args.only:
            tok = tokenizer()
            rows = []
            t0 = time.perf_counter()
            for length in args.lengths:
                for seed in args.seeds:
                    rows.append(await retrieval(client, args.url, tok, length, seed))
                    print("retrieval", json.dumps(rows[-1]), flush=True)
            result["retrieval"] = {
                str(length): {
                    "facts": sum(r["facts"] for r in rows if r["length"] == length),
                    "chains": sum(r["chains"] for r in rows if r["length"] == length),
                    "of": [FACTS * len(args.seeds), CHAINS * len(args.seeds)],
                    "first_s": round(
                        statistics.mean(
                            r["first_s"] for r in rows if r["length"] == length
                        ),
                        1,
                    ),
                }
                for length in args.lengths
            } | {"rows": rows, "seconds": round(time.perf_counter() - t0)}

        if "math" in args.only:
            rows = [json.loads(x) for x in fetch("math500.jsonl", MATH500).splitlines()]
            problems = [
                r
                for r in rows
                if r["level"] == 5 and re.fullmatch(r"-?\d+", r["answer"].strip())
            ][: args.math]
            t0 = time.perf_counter()

            async def one(p: dict[str, str], seed: int):
                prompt = (
                    p["problem"]
                    + "\n\nGive the final answer as a number on the last line."
                )
                sampling = {
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                    "seed": seed,
                }
                msg, usage, _ = await ask(
                    [{"role": "user", "content": prompt}], 8192, True, sampling
                )
                got = last_number(msg.content or "")
                ok = got is not None and abs(got - int(p["answer"])) < 1e-6
                return seed, ok, usage.completion_tokens

            got = await asyncio.gather(
                *(one(p, seed) for seed in args.seeds for p in problems)
            )
            per_seed: dict[str, Seed] = {}
            for seed in args.seeds:
                mine = [(ok, n) for s, ok, n in got if s == seed]
                per_seed[str(seed)] = {
                    "correct": sum(ok for ok, _ in mine),
                    "mean_tokens": round(sum(n for _, n in mine) / len(mine)),
                }
                print("math", seed, per_seed[str(seed)], flush=True)
            result["math"] = {
                "of": len(problems),
                "mean_correct": round(
                    statistics.mean(s["correct"] for s in per_seed.values()), 2
                ),
                "seeds": per_seed,
                "seconds": round(time.perf_counter() - t0),
            }

        if "coding" in args.only:
            result["coding"] = await coding(ask)
            print("coding", result["coding"], flush=True)

        if "tools" in args.only:
            result["tools"] = await tools(ask)
            print("tools", result["tools"], flush=True)

    result["seconds"] = round(time.perf_counter() - t_all)
    print(json.dumps({k: v for k, v in result.items() if k != "retrieval"}))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())

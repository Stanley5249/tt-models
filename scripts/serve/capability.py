"""Capability spot checks of a running Qwen4 server: coding, reasoning, long-context retrieval and
tool calls, scored automatically. Small fixed sets, so that a run takes a few minutes and compares
one serving configuration against another, not against published scores.

    pixi run python scripts/serve/capability.py [--url http://127.0.0.1:8000] [--out FILE] \\
        [--needle 16384 65536 114688] [--only coding reasoning needle tools]

- coding: ten Python functions from a docstring, each run against its unit tests in a subprocess;
- reasoning: twelve arithmetic word problems, scored on the last number of the answer;
- needle: a sentence with a random six-digit code at 10%, 50% and 90% depth of real source text
  of each length, asked for at the end;
- tools: a weather and a clock tool, with prompts that need one, both or none of them.

Requests run with greedy decoding, four at a time. Thinking is on for reasoning, off elsewhere.
"""

import argparse
import asyncio
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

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

REASONING = [
    (
        (
            "A shop sells pencils at 3 for $1.20 and pens at $2.50 each. Mia buys 12 pencils and 3 "
            "pens and pays with a $20 bill. How much change does she get, in dollars?"
        ),
        7.7,
    ),
    (
        (
            "A train leaves at 9:40 and travels 210 km at 84 km/h. How many minutes after 9:00 does "
            "it arrive?"
        ),
        190,
    ),
    ("What is the sum of all positive divisors of 360?", 1170),
    (
        (
            "A rectangle's length is 3 times its width and its perimeter is 96 cm. What is its area "
            "in square centimetres?"
        ),
        432,
    ),
    (
        (
            "Tom is twice as old as Ann was when Tom was as old as Ann is now. Ann is 24. How old is "
            "Tom?"
        ),
        32,
    ),
    ("How many integers from 1 to 1000 are divisible by 3 or 5 but not by 15?", 401),
    (
        (
            "A tank fills in 6 hours with pipe A and in 9 hours with pipe B. Pipe C empties the full "
            "tank in 18 hours. With all three open, how many hours does filling the empty tank take?"
        ),
        4.5,
    ),
    ("What is the remainder when 7^100 is divided by 13?", 9),
    (
        (
            "In how many ways can 5 different books be arranged on a shelf if two particular books "
            "must not be next to each other?"
        ),
        72,
    ),
    (
        (
            "A price rises by 20% and then falls by 25%. The final price is $54. What was the "
            "original price in dollars?"
        ),
        60,
    ),
    (
        (
            "The mean of five numbers is 18. Removing one number makes the mean 16. What number was "
            "removed?"
        ),
        26,
    ),
    ("How many trailing zeros does 125! have?", 31),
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


async def chat(client, url, messages, max_tokens, thinking, tools=None):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if tools:
        body |= {"tools": tools, "tool_choice": "auto"}
    t0 = time.perf_counter()
    r = await client.post(url + "/v1/chat/completions", json=body)
    r.raise_for_status()
    d = r.json()
    return d["choices"][0]["message"], d["usage"], time.perf_counter() - t0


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


def haystack(tokens: int) -> str:
    """About `tokens` tokens of tt-metal sources (3.9 characters per token on these files)."""
    root = Path("../tt-metal/tt_metal")
    parts, size = [], 0
    for p in sorted(root.rglob("*.hpp")):
        text = p.read_text(errors="ignore")
        parts.append(f"\n// File: {p.relative_to(root)}\n{text}")
        size += len(text)
        if size > tokens * 3.9:
            break
    return "".join(parts)[: int(tokens * 3.9)]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--needle", type=int, nargs="*", default=[16384, 65536, 114688])
    ap.add_argument(
        "--only", nargs="*", default=["coding", "reasoning", "needle", "tools"]
    )
    args = ap.parse_args()
    gate = asyncio.Semaphore(4)
    result: dict = {}
    async with httpx.AsyncClient(timeout=3600) as client:

        async def ask(*a, **k):
            async with gate:
                return await chat(client, args.url, *a, **k)

        if "coding" in args.only:

            async def one_code(sig, tests):
                prompt = (
                    "Implement this Python function. Reply with one ```python block holding the "
                    f"complete function and any imports.\n\n{sig}\n"
                )
                msg, _, _ = await ask(
                    [{"role": "user", "content": prompt}], 2048, False
                )
                return run_tests(code_of(msg.get("content") or ""), tests)

            got = await asyncio.gather(*(one_code(s, t) for s, t in CODING))
            result["coding"] = {"passed": sum(got), "of": len(got)}
            print("coding", result["coding"], flush=True)

        if "reasoning" in args.only:

            async def one_reason(q, want):
                prompt = q + " Give the final answer as a number on the last line."
                msg, usage, _ = await ask(
                    [{"role": "user", "content": prompt}], 8192, True
                )
                got = last_number(msg.get("content") or "")
                return got is not None and abs(got - want) < 1e-6, usage[
                    "completion_tokens"
                ]

            got = await asyncio.gather(*(one_reason(q, a) for q, a in REASONING))
            result["reasoning"] = {
                "correct": sum(g for g, _ in got),
                "of": len(got),
                "mean_tokens": round(sum(n for _, n in got) / len(got)),
            }
            print("reasoning", result["reasoning"], flush=True)

        if "needle" in args.only:
            rng = random.Random(0)
            rows = []
            for length in args.needle:
                text = haystack(length)
                for depth in (0.1, 0.5, 0.9):
                    code = rng.randrange(100000, 999999)
                    at = text.rfind("\n", 0, int(len(text) * depth)) + 1
                    doc = (
                        text[:at]
                        + f"// NOTE: the deployment passcode is {code}.\n"
                        + text[at:]
                    )
                    prompt = (
                        doc
                        + "\n\nWhat is the deployment passcode mentioned in a NOTE comment "
                        "above? Answer with the number only."
                    )
                    msg, usage, dt = await ask(
                        [{"role": "user", "content": prompt}], 32, False
                    )
                    ok = str(code) in (msg.get("content") or "")
                    rows.append(
                        {
                            "prompt_tokens": usage["prompt_tokens"],
                            "depth": depth,
                            "found": ok,
                            "seconds": round(dt, 1),
                        }
                    )
                    print("needle", rows[-1], flush=True)
            result["needle"] = {
                "found": sum(r["found"] for r in rows),
                "of": len(rows),
                "rows": rows,
            }

        if "tools" in args.only:

            async def one_tool(prompt, want):
                msg, _, _ = await ask(
                    [{"role": "user", "content": prompt}],
                    1024,
                    False,
                    tools=[WEATHER, CLOCK],
                )
                calls = msg.get("tool_calls") or []
                names = {c["function"]["name"] for c in calls}
                try:
                    args_ok = all(
                        isinstance(json.loads(c["function"]["arguments"]), dict)
                        for c in calls
                    )
                except json.JSONDecodeError:
                    args_ok = False
                if not want:
                    return not calls and bool(msg.get("content"))
                return names == want and args_ok

            got = await asyncio.gather(*(one_tool(p, w) for p, w in TOOLS))
            result["tools"] = {"passed": sum(got), "of": len(got)}
            print("tools", result["tools"], flush=True)

    print(json.dumps(result))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())

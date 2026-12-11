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
- coding and tools: `capability.py`'s sets, greedy.

The texts download once to `cache/texts/`. Each seed's results are kept, so that two servers
compare per seed and as a mean.
"""

import argparse
import asyncio
import json
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path

import httpx
from capability import (
    CLOCK,
    CODING,
    MODEL,
    TOOLS,
    WEATHER,
    code_of,
    last_number,
    run_tests,
)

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


def fetch(name: str, url: str) -> str:
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 - fixed URLs
            path.write_bytes(r.read())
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


def retrieval_case(text: str, tok, length: int, seed: int):
    """A document of about `length` tokens with facts and chains, and the questions with their
    answers."""
    rng = random.Random(seed * 1_000_003 + length)
    # whole paragraphs from a random start, cut to the token budget left after the insertions
    paras = [p for p in text.split("\n\n") if p.strip()]
    start = rng.randrange(len(paras))
    paras = paras[start:] + paras[:start]
    budget = length - 3000  # the insertions and the questions
    body, used = [], 0
    for p in paras:
        n = len(tok.encode(p).ids) + 1
        if used + n > budget:
            break
        body.append(p)
        used += n
    keys = rng.sample(
        [(a, b) for a in ADJECTIVES.split() for b in ANIMALS.split()], FACTS
    )
    inserts, questions = [], []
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
    doc, at = [], 0
    for k in order:
        depth, sentence = inserts[k]
        cut = int(depth * len(body))
        doc += body[at:cut]
        doc.append(sentence)
        at = cut
    doc += body[at:]
    rng.shuffle(questions)
    return "\n\n".join(doc), questions


async def chat(client, url, messages, max_tokens, thinking, sampling=None, tools=None):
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
    d = r.json()
    return d["choices"][0]["message"], d["usage"], time.perf_counter() - t0


async def retrieval(client, url, tok, length: int, seed: int) -> dict:
    doc, questions = retrieval_case(novel_text(), tok, length, seed)
    head = f"{doc}\n\nAnswer my questions about the text above. Reply with the number only.\n\n"
    messages, rows, prompt_tokens = [], [], 0
    for i, (q, want, depth) in enumerate(questions):
        messages.append({"role": "user", "content": (head if i == 0 else "") + q})
        msg, usage, dt = await chat(client, url, messages, 24, False)
        reply = (msg.get("content") or "").strip()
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
            prompt_tokens = usage["prompt_tokens"]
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
    result: dict = {}
    t_all = time.perf_counter()
    async with httpx.AsyncClient(timeout=3600) as client:

        async def ask(*a, **k):
            async with gate:
                return await chat(client, args.url, *a, **k)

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

            async def one(p, seed):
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
                got = last_number(msg.get("content") or "")
                ok = got is not None and abs(got - int(p["answer"])) < 1e-6
                return seed, ok, usage["completion_tokens"]

            got = await asyncio.gather(
                *(one(p, seed) for seed in args.seeds for p in problems)
            )
            per_seed = {}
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

    result["seconds"] = round(time.perf_counter() - t_all)
    print(json.dumps({k: v for k, v in result.items() if k != "retrieval"}))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())

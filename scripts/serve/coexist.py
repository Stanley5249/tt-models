"""A short stream decodes while a long prompt arrives: how the two share the server.

    pixi run python scripts/serve/coexist.py [--long 32768] [--url http://127.0.0.1:8000]

Reports the long request's TTFT and decode rate, and the short stream's steps per second (streamed
chunks: an MTP step sends its tokens in one) before and during the long prefill, and its longest
gap while the long prompt prefills. Both requests are greedy.
"""

import argparse
import asyncio
import itertools
import json
import time

import httpx
from quality import novel_text, tokenizer


def haystack(tokens: int) -> str:
    """The first `tokens` tokens of the quality benchmark's novels."""
    tok = tokenizer()
    return tok.decode(tok.encode(novel_text()[: tokens * 6]).ids[:tokens])


async def stream(client, url, prompt, n, marks):
    body = {
        "model": "qwen4",
        "prompt": prompt,
        "max_tokens": n,
        "temperature": 0,
        "stream": True,
        "ignore_eos": True,
    }
    async with client.stream("POST", url + "/v1/completions", json=body) as r:
        async for line in r.aiter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                d = json.loads(line[6:])
                if d["choices"] and d["choices"][0]["text"]:
                    marks.append(time.perf_counter())


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--long", type=int, default=32768, help="prompt tokens, roughly")
    args = ap.parse_args()
    async with httpx.AsyncClient(timeout=3600) as client:
        short, long = [], []
        task = asyncio.create_task(
            stream(
                client,
                args.url,
                "Write a long, detailed story about a lighthouse keeper.",
                1500,
                short,
            )
        )
        await asyncio.sleep(3)
        t0 = time.perf_counter()
        await stream(client, args.url, haystack(args.long), 64, long)
        await task
    ttft = long[0] - t0
    gaps = [b - a for a, b in itertools.pairwise(short) if t0 < b <= long[0]]
    before = [b - a for a, b in itertools.pairwise(short) if b < t0]
    during = [m for m in short if t0 < m <= long[0]]
    print(
        json.dumps(
            {
                "long_tokens": args.long,
                "long_ttft_s": round(ttft, 2),
                "long_steps_s": round((len(long) - 1) / (long[-1] - long[0]), 1),
                "short_steps_s_before": round(len(before) / sum(before), 1),
                "short_steps_s_during": round(len(during) / ttft, 2),
                "short_max_gap_s": round(max(gaps), 2) if gaps else None,
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(main())

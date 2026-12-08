# ruff: noqa: INP001, T201 -- standalone measurement client
import json
import time
import urllib.request
from pathlib import Path

c = json.loads(
    (
        Path(__file__).resolve().parent.parent
        / "2026-12-08-qwen4-traced-serving/parity.json"
    ).read_text()
)[0]
p = "<|im_start|>user\n" + c["prompt"] + "<|im_end|>\n<|im_start|>assistant\n"
for i in range(4):
    payload = {
        "model": "qwen4",
        "prompt": p,
        "max_tokens": 128,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": True,
    }
    request = urllib.request.Request(
        "http://127.0.0.1:8123/v1/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    ids = []
    events = []
    with urllib.request.urlopen(request, timeout=90) as response:  # noqa: S310 - fixed loopback service
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            ch = json.loads(line[6:])["choices"][0]
            tokens = ch.get("token_ids") or []
            if tokens:
                events.append((time.perf_counter(), len(tokens)))
                ids.extend(tokens)
    assert len(ids) == 128, (len(ids), ch)
    print(
        json.dumps(
            {
                "run": i,
                "first_event_tokens": events[0][1],
                "events": len(events),
                "rate": (len(ids) - events[0][1]) / (events[-1][0] - events[0][0]),
                "first_difference": next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(c["generated_token_ids"], ids))
                        if a != b
                    ),
                    None,
                ),
            }
        ),
        flush=True,
    )

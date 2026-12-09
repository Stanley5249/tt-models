"""The Qwen4 serving regression suite against a running `just serve-qwen4`, about 15 minutes.

    pixi run python scripts/serve/regress.py artifacts/regress/<label>

Runs, in order, and keeps each one's output in the directory:

- `serve_check.py` raw, arrival, cancel, prefix, seeded and isolation: request lifecycle;
- `capability.py`: coding, reasoning, needles at 16K, 64K and 112K, tool calls;
- `replay.py` of the Pi sessions fix-bug and explain: agent TTFT and decode;
- `coexist.py`: a 32K prompt arriving while a short stream decodes.

`summary.json` collects the headline numbers. The teacher-forced KL against the BF16 checkpoint
needs the device without a server; see `scripts/accuracy/qwen4_kl.py`.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent


def run(out: Path, name: str, *args: str) -> str:
    t0 = time.perf_counter()
    r = subprocess.run(  # noqa: S603 - our own scripts
        [sys.executable, *args], capture_output=True, text=True, check=False
    )
    text = r.stdout + r.stderr
    (out / f"{name}.txt").write_text(text)
    print(
        f"{name}: exit {r.returncode} in {time.perf_counter() - t0:.0f} s", flush=True
    )
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    checks = ["raw", "arrival", "cancel", "prefix", "seeded", "isolation"]
    text = run(
        out,
        "serve_check",
        str(HERE / "serve_check.py"),
        "--url",
        args.url,
        "--model",
        "qwen4",
        *checks,
    )
    summary["serve_check"] = text.strip().splitlines()[-1:] if text else []
    cap = out / "capability.json"
    run(
        out,
        "capability",
        str(HERE / "capability.py"),
        "--url",
        args.url,
        "--out",
        str(cap),
    )
    if cap.exists():
        c = json.loads(cap.read_text())
        summary["capability"] = {
            k: {x: y for x, y in v.items() if x != "rows"} for k, v in c.items()
        }
    for session in ("fix-bug", "explain"):
        text = run(
            out,
            f"replay-{session}",
            str(HERE / "replay.py"),
            str(HERE / "sessions" / f"pi-{session}.jsonl.gz"),
            "--url",
            args.url + "/v1/chat/completions",
        )
        m = re.search(r"= ([\d.]+) tok/s; ttft ([\d.]+) s; decode ([\d.]+) tok/s", text)
        if m:
            summary[f"replay-{session}"] = {
                "overall_tok_s": float(m[1]),
                "ttft_total_s": float(m[2]),
                "decode_tok_s": float(m[3]),
            }
    text = run(out, "coexist", str(HERE / "coexist.py"), "--url", args.url)
    lines = [x for x in text.splitlines() if x.startswith("{")]
    if lines:
        summary["coexist"] = json.loads(lines[-1])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""The Qwen4 serving regression suite against a running `just serve-qwen4`, about 25 minutes.

    pixi run python scripts/serve/regress.py artifacts/regress/<label> [--lengths 32768 114688]

Runs, in order, and keeps each one's output in the directory:

- `serve_check.py` raw, arrival, cancel, prefix, seeded and isolation: request lifecycle;
- `quality.py`: retrieval of 48 facts and 6 variable chains at each of `--lengths`, MATH-500
  level 5 with thinking, coding and tool calls, three seeds;
- `replay.py` of the Pi sessions fix-bug and explain: agent TTFT and decode;
- `coexist.py`: a 32K prompt arriving while a short stream decodes.

`summary.json` collects the headline numbers. The teacher-forced KL against the BF16 checkpoint
needs the device without a server; see `scripts/accuracy/qwen4_kl.py`.
A failed client makes the suite exit nonzero after the remaining checks. A client
that exceeds 30 minutes stops the suite immediately and leaves its partial log.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--lengths", nargs="*", default=["32768", "114688"])
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    failed: list[str] = []
    # Do not report a previous run if this suite is interrupted or a client fails.
    quality = out / "quality.json"
    for path in (quality, out / "summary.json"):
        path.unlink(missing_ok=True)

    def run(name: str, *args: str) -> str:
        t0 = time.perf_counter()
        log = out / f"{name}.txt"
        try:
            r = subprocess.run(  # noqa: S603 - our own scripts
                [sys.executable, *args],
                capture_output=True,
                text=True,
                check=False,
                timeout=1800,
            )
        except subprocess.TimeoutExpired as error:
            log.write_bytes((error.stdout or b"") + (error.stderr or b""))
            sys.exit(f"{name} timed out after 30 minutes. See {log}")
        log.write_text(r.stdout + r.stderr)
        print(
            f"{name}: exit {r.returncode} in {time.perf_counter() - t0:.0f} s",
            flush=True,
        )
        if r.returncode:
            failed.append(name)
        return r.stdout

    checks = ["raw", "arrival", "cancel", "prefix", "seeded", "isolation"]
    text = run(
        "serve_check",
        str(HERE / "serve_check.py"),
        "--url",
        args.url,
        "--model",
        "qwen4",
        *checks,
    )
    summary["serve_check"] = text.strip().splitlines()[-1:] if text else []
    run(
        "quality",
        str(HERE / "quality.py"),
        "--url",
        args.url,
        "--out",
        str(quality),
        "--lengths",
        *args.lengths,
    )
    if quality.exists():
        q = json.loads(quality.read_text())
        q["retrieval"] = {k: v for k, v in q["retrieval"].items() if k != "rows"}
        summary["quality"] = q
    for session in ("fix-bug", "explain"):
        text = run(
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
    text = run("coexist", str(HERE / "coexist.py"), "--url", args.url)
    lines = [x for x in text.splitlines() if x.startswith("{")]
    if lines:
        summary["coexist"] = json.loads(lines[-1])
    if failed:
        summary["failed"] = failed
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

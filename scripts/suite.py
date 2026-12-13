"""Validate a change on the N300 in one command: a teacher-forced KL gate on the device, then a
server with request checks and Pi replays, compared against a baseline run.

    pixi run python scripts/suite.py quick artifacts/suite/<label> [--baseline artifacts/suite/<base>]
    pixi run python scripts/suite.py full artifacts/suite/<label> [--baseline ...] [-- <serve args>]

- kl, about 30 seconds: only the KL step of quick, for changes that must keep the numerics;
- quick, about 2.5 minutes: KL of the four short texts at width 4, then `just serve-qwen4`, the
  lifecycle checks and one replay of the Pi fix-bug session;
- full, about 26 minutes: KL of the short texts at widths 1, 2, 4 and 8 and of the long text,
  every lifecycle check, quality with three seeds, three alternating replays of both Pi sessions,
  a 32K prompt next to a decoding stream and one 161K retrieval.

The suite keeps each step's log. `results.json` collects the metrics, the commit
and each step's time. The server starts in its own session and stops with SIGTERM to `vllm serve`,
so no process keeps the device. With `--baseline`, the suite prints each metric next to the
baseline's and exits nonzero on a regression: higher KL, lower top-1, slower replays or lower
quality scores beyond the tolerances below. A successful Qwen4 comparison drops byte-identical copies of baseline
logits unless you pass --keep-logits.
"""

import argparse
import filecmp
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
KL_TEXTS = ROOT / "cache/qwen4-kl"
DEVICE = "/dev/tenstorrent/0"
# A single replay from a fresh server repeated within 1%; the medians of three within 0.5%.
REPLAY_TOLERANCE = {"kl": 0.03, "quick": 0.03, "full": 0.02}
KL_TOLERANCE = 0.02  # relative; the device is deterministic, so any change shows
TOP1_TOLERANCE = 0.01
DECODE_TOLERANCE = 0.03  # Gemma's mean step time, from 100 steps after warm-up


class Server:
    """`just serve-<model>` in its own session; stopping it frees the device and the port."""

    def __init__(self, model: str, args: list[str], log: Path, port: int):
        self.url = f"http://127.0.0.1:{port}"
        busy(port)
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "PORT": str(port)}
        self.log = log
        self.proc = subprocess.Popen(  # noqa: S603 - our own recipe
            ["just", f"serve-{model}", *args],  # noqa: S607
            cwd=ROOT,
            env=env,
            stdout=log.open("w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def wait(self, timeout: float = 1200) -> float:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            if self.proc.poll() is not None:
                tail = self.log.read_text().splitlines()[-20:]
                raise RuntimeError("the server exited:\n" + "\n".join(tail))
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2):  # noqa: S310
                    return time.perf_counter() - t0
            except OSError:
                time.sleep(1)
        raise TimeoutError(f"the server was not ready after {timeout:.0f} s")

    def pids(self) -> list[int]:
        out = subprocess.run(  # noqa: S603
            ["pgrep", "-s", str(self.proc.pid)],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        return [int(p) for p in out.split()]

    def stop(self, timeout: float = 120) -> None:
        # SIGTERM to the vllm serve process shuts the engine down in order; the Rust frontend and
        # the just wrapper follow. Signalling them first can leave the engine holding the device.
        for pid in self.pids():
            try:
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
            except OSError:
                continue
            if b"bin/vllm serve" in cmd:
                os.kill(pid, signal.SIGTERM)
        t0 = time.perf_counter()
        # Reaping `just` matters: as a zombie it would stay in the session's process list.
        while (
            self.proc.poll() is None or self.pids()
        ) and time.perf_counter() - t0 < timeout:
            time.sleep(0.5)
        for pid in self.pids():
            os.kill(pid, signal.SIGKILL)
        self.proc.wait()


def busy(port: int | None = None) -> None:
    """Refuse to start while another process holds the device or the port."""
    fuser = ["fuser", "-s", DEVICE]
    if subprocess.run(fuser, check=False).returncode == 0:  # noqa: S603
        sys.exit(f"{DEVICE} is in use; stop that process first")
    if port is not None:
        listening = subprocess.run(  # noqa: S603
            ["ss", "-ltnH", f"sport = :{port}"],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        if listening.strip():
            sys.exit(f"port {port} is in use")


class Suite:
    def __init__(self, out: Path, tier: str, src: Path):
        self.out = out
        self.tier = tier
        self.results: dict = {
            "tier": tier,
            "commit": git(src, "rev-parse", "HEAD"),
            "dirty": bool(git(src, "status", "--porcelain", "--untracked-files=no")),
            "steps": {},
        }
        self.failed: list[str] = []

    def run(self, name: str, script: str, *args: str, timeout: float = 1800) -> str:
        """Run one of our scripts; its output goes to <name>.txt."""
        t0 = time.perf_counter()
        log = self.out / f"{name}.txt"
        try:
            r = subprocess.run(  # noqa: S603 - our own scripts
                [sys.executable, str(SCRIPTS / script), *args],
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
                cwd=ROOT,
            )
            text, code = r.stdout + r.stderr, r.returncode
            stdout = r.stdout
        except subprocess.TimeoutExpired as error:
            text, code, stdout = (
                str(error.stdout or "") + str(error.stderr or ""),
                -1,
                "",
            )
        log.write_text(text)
        seconds = round(time.perf_counter() - t0, 1)
        self.results["steps"][name] = {"exit": code, "seconds": seconds}
        print(f"{name}: exit {code} in {seconds:.0f} s", flush=True)
        if code:
            self.failed.append(name)
        return stdout

    def kl(self, texts: dict[str, list[str]]) -> None:
        busy()
        for text, widths in texts.items():
            out = self.out / f"kl-{text}.json"
            self.run(
                f"kl-{text}",
                "accuracy/qwen4_kl.py",
                "device",
                str(KL_TEXTS / f"{text}.pt"),
                "--widths",
                *widths,
                "--save",
                str(self.out / f"logits-{text}.pt"),
                "--out",
                str(out),
            )
            if out.exists():
                self.results.setdefault("kl", {})[text] = json.loads(out.read_text())

    def gemma_kl(self, offsets: list[str]) -> None:
        busy()
        out = self.out / "kl-gemma.json"
        self.run(
            "kl-gemma",
            "accuracy/compare.py",
            "--decode-steps",
            "64",
            "--offsets",
            *offsets,
            "--out",
            str(out),
        )
        if out.exists():
            rows = json.loads(out.read_text())["rows"]
            self.results.setdefault("kl", {})["gemma"] = {
                "1": {
                    "positions": len(rows),
                    "kl": statistics.mean(r["kl"] for r in rows),
                    "top1": statistics.mean(r["top1"] for r in rows),
                }
            }
            self.results["kl_rows"] = [r["kl"] for r in rows]

    def gemma_decode(self) -> None:
        busy()
        out = self.out / "decode-gemma.json"
        self.run(
            "decode-gemma", "bench/decode.py", "--batches", "1", "4", "--out", str(out)
        )
        if out.exists():
            rows = json.loads(out.read_text())
            self.results["decode"] = {
                f"b{r['batch']}-{r['mode']}": r["mean_ms"] for r in rows
            }
            self.results["decode_tokens"] = [r["tokens"] for r in rows]

    def serve_check(self, url: str, model: str, checks: list[str]) -> None:
        text = self.run(
            "serve_check",
            "serve/serve_check.py",
            "--url",
            url,
            "--model",
            model,
            *checks,
        )
        self.results["serve_check"] = (text.strip().splitlines() or ["no output"])[-1]

    def replay(self, url: str, session: str, run: int) -> None:
        name = f"replay-{session}-{run}"
        path = self.out / f"{name}.json"
        self.run(
            name,
            "serve/replay.py",
            str(SCRIPTS / f"serve/sessions/pi-{session}.jsonl.gz"),
            "--url",
            f"{url}/v1/chat/completions",
            "--out",
            str(path),
        )
        if not path.exists():
            return
        rows = json.loads(path.read_text())["requests"]
        wall = sum(r["total"] for r in rows)
        ttft = sum(r["ttft"] for r in rows)
        out = sum(r["output"] for r in rows)
        self.results.setdefault("replay", {}).setdefault(session, []).append(
            {
                "overall_tok_s": round(out / wall, 2),
                "decode_tok_s": round(
                    sum(r["output"] - 1 for r in rows) / (wall - ttft), 2
                ),
                "ttft_s": round(ttft, 2),
                "kept": sum(r["kept"] is not False for r in rows),
            }
        )

    def quality(self, url: str, name: str, *args: str) -> None:
        path = self.out / f"{name}.json"
        self.run(name, "serve/quality.py", "--url", url, "--out", str(path), *args)
        if path.exists():
            q = json.loads(path.read_text())
            q.get("retrieval", {}).pop("rows", None)
            self.results[name] = q

    def coexist(self, url: str) -> None:
        text = self.run("coexist", "serve/coexist.py", "--url", url)
        lines = [x for x in text.splitlines() if x.startswith("{")]
        if lines:
            self.results["coexist"] = json.loads(lines[-1])


def git(where: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=where,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def metrics(results: dict) -> dict[str, float]:
    """The comparable numbers of a run, flattened, with the replay runs as medians."""
    flat: dict[str, float] = {}
    for text, widths in results.get("kl", {}).items():
        for width, m in widths.items():
            flat[f"kl.{text}.w{width}"] = m["kl"]
            flat[f"top1.{text}.w{width}"] = m["top1"]
    for session, runs in results.get("replay", {}).items():
        for key in ("overall_tok_s", "decode_tok_s"):
            flat[f"replay.{session}.{key}"] = statistics.median(r[key] for r in runs)
    for key, ms in results.get("decode", {}).items():
        flat[f"decode_ms.{key}"] = ms
    for name in ("quality", "capacity"):
        q = results.get(name, {})
        for length, r in q.get("retrieval", {}).items():
            if not isinstance(r, dict):
                continue
            flat[f"{name}.retrieval.{length}.facts"] = r["facts"]
            flat[f"{name}.retrieval.{length}.chains"] = r["chains"]
        if "math" in q:
            seeds = q["math"]["seeds"].values()
            flat[f"{name}.math"] = statistics.mean(s["correct"] for s in seeds)
        for key in ("coding", "tools"):
            if key in q:
                flat[f"{name}.{key}"] = q[key]["passed"]
    return flat


def verdict(key: str, base: float, new: float, tier: str) -> str:
    if key.startswith("kl."):
        return "worse" if new > base * (1 + KL_TOLERANCE) else ""
    if key.startswith("top1."):
        return "worse" if new < base - TOP1_TOLERANCE else ""
    if key.startswith("replay."):
        return "worse" if new < base * (1 - REPLAY_TOLERANCE[tier]) else ""
    if key.startswith("decode_ms."):
        return "worse" if new > base * (1 + DECODE_TOLERANCE) else ""
    # quality scores: greedy items repeat, math samples; allow one item of noise
    return "worse" if new < base - 1 else ""


def compare(results: dict, base: dict, tier: str) -> list[str]:
    new_m, base_m = metrics(results), metrics(base)
    worse = []
    print(f"\n{'metric':42} {'baseline':>10} {'this run':>10}")
    for key in sorted(new_m.keys() & base_m.keys()):
        v = verdict(key, base_m[key], new_m[key], tier)
        if v:
            worse.append(key)
        print(f"{key:42} {base_m[key]:10.4g} {new_m[key]:10.4g} {v}")
    return worse


def same_logits(out: Path, base: Path, results: dict, base_results: dict) -> dict:
    """KL(baseline device logits || this run's) per Qwen4 text, 0 for bit-identical logits; for
    Gemma, whether every row's KL and every decoded token repeat."""
    found: dict = {}
    for key in ("kl_rows", "decode_tokens"):
        if key in results and key in base_results:
            found[key] = results[key] == base_results[key]
    for path in sorted(out.glob("logits-*.pt")):
        other = base / path.name
        if not other.exists():
            continue
        text = path.stem.removeprefix("logits-")
        # qwen4_kl.py saves the logits of the first width it runs
        mine = list(results.get("kl", {}).get(text, {}))[:1]
        theirs = list(base_results.get("kl", {}).get(text, {}))[:1]
        if mine != theirs:
            continue
        a, b = torch.load(other), torch.load(path)
        if any(not torch.equal(x["ids"], y["ids"]) for x, y in zip(a, b, strict=True)):
            continue
        p = torch.cat([x["logits"] for x in a]).double().log_softmax(-1)
        q = torch.cat([y["logits"] for y in b]).double().log_softmax(-1)
        found[text] = (p.exp() * (p - q)).sum(-1).max().item()
    return found


def server_steps(suite: Suite, url: str, model: str, *, full: bool) -> None:
    checks = ["raw", "arrival", "cancel", "prefix", "seeded", "isolation"]
    if model == "gemma4":
        suite.serve_check(url, "gemma4", checks)
    elif full:
        suite.serve_check(url, "qwen4", checks)
        suite.quality(url, "quality")
        for run in (1, 2, 3):
            for session in ("fix-bug", "explain"):
                suite.replay(url, session, run)
        suite.coexist(url)
        suite.quality(
            url,
            "capacity",
            "--only",
            "retrieval",
            "--lengths",
            "161000",
            "--seeds",
            "0",
        )
    else:
        suite.serve_check(url, "qwen4", [c for c in checks if c != "arrival"])
        suite.replay(url, "fix-bug", 1)


def serve(suite: Suite, args: argparse.Namespace, *, full: bool) -> None:
    server = Server(args.model, args.serve_args, args.out / "server.log", args.port)
    try:
        suite.results["steps"]["serve"] = {
            "exit": 0,
            "seconds": round(server.wait(), 1),
        }
        server_steps(suite, server.url, args.model, full=full)
    except (RuntimeError, TimeoutError) as error:
        print(error, file=sys.stderr)
        suite.failed.append("serve")
    finally:
        t0 = time.perf_counter()
        server.stop()
        suite.results["steps"]["stop"] = {
            "exit": 0,
            "seconds": round(time.perf_counter() - t0, 1),
        }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tier", choices=["kl", "quick", "full"])
    ap.add_argument("--model", choices=["qwen4", "gemma4"], default="qwen4")
    ap.add_argument("out", type=Path)
    ap.add_argument("--baseline", type=Path, help="an earlier run's directory")
    ap.add_argument(
        "--keep-logits",
        action="store_true",
        help="keep duplicate Qwen4 logits to reuse this run as a baseline",
    )
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-kl", action="store_true", help="skip the device KL step")
    ap.add_argument(
        "--src",
        type=Path,
        help="measure another checkout, such as a worktree of the baseline commit",
    )
    ap.add_argument(
        "serve_args", nargs="*", help="after --: arguments of the serve recipe"
    )
    args = ap.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error("choose a new or empty output directory")
    if args.baseline and not (args.baseline / "results.json").is_file():
        ap.error("missing baseline results.json")
    if args.baseline and args.model == "qwen4" and not args.no_kl:
        for text in ("short", "long") if args.tier == "full" else ("short",):
            if not (args.baseline / f"logits-{text}.pt").is_file():
                ap.error(
                    f"missing baseline logits-{text}.pt. Use the original baseline or rerun with --keep-logits"
                )
    return args


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.src:
        # The server and the KL step import tt_models from here before the editable install.
        paths = [str(args.src.resolve() / "src"), os.environ.get("PYTHONPATH")]
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    suite = Suite(args.out, args.tier, args.src or ROOT)
    suite.results["serve_args"] = args.serve_args
    suite.results["pythonpath"] = os.environ.get("PYTHONPATH", "")
    t0 = time.perf_counter()
    full = args.tier == "full"
    gemma = args.model == "gemma4"
    suite.results["model"] = args.model
    if gemma:
        if not args.no_kl:
            suite.gemma_kl(["0", "1024", "2048", "3072"] if full else ["0", "1024"])
        if args.tier != "kl":
            suite.gemma_decode()
    elif not args.no_kl:
        suite.kl(
            {"short": ["4", "1", "2", "8"], "long": ["4"]} if full else {"short": ["4"]}
        )
    if args.tier != "kl":
        serve(suite, args, full=full)
    suite.results["seconds"] = round(time.perf_counter() - t0)
    suite.results["failed"] = suite.failed
    worse: list[str] = []
    if args.baseline:
        base = json.loads((args.baseline / "results.json").read_text())
        worse = compare(suite.results, base, args.tier)
        suite.results["same_logits"] = same_logits(
            args.out, args.baseline, suite.results, base
        )
        if args.tier == "kl" and any(
            v is False or (not isinstance(v, bool) and v != 0)
            for v in suite.results["same_logits"].values()
        ):
            worse.append("same_logits")
        suite.results["worse"] = worse
        print("max KL to the baseline's device logits:", suite.results["same_logits"])
    (args.out / "results.json").write_text(json.dumps(suite.results, indent=1) + "\n")
    print(
        f"\n{args.tier} in {suite.results['seconds']} s; failed: {suite.failed or 'none'}"
    )
    if suite.failed or worse:
        sys.exit(1)
    if args.baseline and not args.keep_logits and not gemma:
        for text, kl in suite.results["same_logits"].items():
            path = args.out / f"logits-{text}.pt"
            if kl == 0 and filecmp.cmp(path, args.baseline / path.name, shallow=False):
                path.unlink()


if __name__ == "__main__":
    main()

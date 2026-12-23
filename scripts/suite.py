"""Validate a change on the N300 in one command: a teacher-forced KL gate on the device, then a
server with request checks and Pi replays, compared against a baseline run.

    pixi run python scripts/suite.py quick /tmp/tt-models/suite/<label> [--baseline /tmp/tt-models/suite/<base>]
    pixi run python scripts/suite.py long /tmp/tt-models/suite/<label> [--baseline ...]
    pixi run python scripts/suite.py full /tmp/tt-models/suite/<label> [--baseline ...] [-- <serve args>]

- kl, about 1 minute: only the KL step of quick, for changes that must keep the numerics;
- quick, 4 to 5 minutes: KL of the four short texts at width 4, then `just serve-qwen4`, the
  lifecycle checks and one replay of the Pi fix-bug session;
- long, about 7 minutes: quick, the KL of every width and of the long text, a 32K prompt next to
  a decoding stream and one 161K retrieval. It shows whether long contexts still work. If the
  logits also repeat the baseline's, the quality scores of full add little;
- full, about 26 minutes: KL of the short texts at widths 1, 2, 4 and 8 and of the long text,
  every lifecycle check, quality with three seeds, three alternating replays of both Pi sessions,
  a 32K prompt next to a decoding stream and one 161K retrieval.

The suite keeps each step's log and prints its standard output as it arrives. While a step runs,
a heartbeat line every minute shows the elapsed time and, once the server is up, the engine
steps, running and waiting requests and generated tokens from vLLM's /metrics. The engine step
counter advances on every prefill chunk too, so a slow step keeps it moving: a step whose requests
see no engine step for `--stall-after` seconds is stopped as stalled, and a step stops at once when
the server exits. `results.json` collects the metrics, the commit and each step's time. The server starts in its own session and stops with SIGTERM to `vllm serve`,
so no process keeps the device. SIGTERM to the suite stops it as Ctrl-C does, and a Ctrl-C while
the server stops waits for the stop. A lock file keeps a second suite from starting. With `--baseline`, the suite prints each metric next to the
baseline's and exits nonzero on a regression: higher KL, lower top-1, slower replays or lower
quality scores beyond the tolerances below. A successful Qwen4 comparison drops byte-identical copies of baseline
logits unless you pass --keep-logits.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import filecmp
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

import httpx
import torch
from accuracy.divergence import row_kl
from accuracy.schemas import COMPARE, KL, KL_BY_WIDTH
from bench.schemas import DECODE
from pydantic import TypeAdapter
from serve.api import Engine
from serve.api import metrics as server_metrics
from serve.replay import Totals
from serve.schemas import COEXIST, QUALITY, REPLAY, Coexist, Quality

from tt_models.common.cache import CACHE

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable
    from typing import TextIO


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
KL_TEXTS = CACHE / "qwen4-kl"
DEVICE = "/dev/tenstorrent/0"
# Held for a whole run, so a second suite fails at once instead of racing for the device.
LOCK = Path(tempfile.gettempdir()) / "tt-models-suite.lock"
# A single replay from a fresh server repeated within 1%; the medians of three within 0.5%.
LONG_TIERS = {"long", "full"}
REPLAY_TOLERANCE = {"kl": 0.03, "quick": 0.03, "long": 0.03, "full": 0.02}
KL_TOLERANCE = 0.02  # relative; the device is deterministic, so any change shows
TOP1_TOLERANCE = 0.01
DECODE_TOLERANCE = 0.03  # Gemma's mean step time, from 100 steps after warm-up
HEARTBEAT = 60.0  # seconds between progress lines of a running step
START_TIMEOUT = 1200
STEP_TIMEOUT = 1800
POLL = 5.0  # seconds between checks of a running step
# An engine step, prefill chunks included, takes at most a few seconds; warm-up is not a step.
STALL_AFTER = 300.0


class Step(TypedDict):
    exit: int
    seconds: float
    reason: NotRequired[str]  # why the suite stopped the step


class ReplayRun(TypedDict):
    overall_tok_s: float
    decode_tok_s: float
    ttft_s: float
    kept: int


class Results(TypedDict, total=False):
    """results.json. Each key is set by the step that measures it, so a run has a subset."""

    tier: str
    commit: str
    dirty: bool
    model: str
    serve_args: list[str]
    pythonpath: str
    steps: dict[str, Step]
    kl: dict[str, dict[str, KL]]  # text -> width -> KL
    kl_rows: list[float]  # Gemma's KL per position
    decode: dict[str, float]  # "b{batch}-{mode}" -> mean ms
    decode_tokens: list[list[list[int]]]
    serve_check: str  # the last line of its output
    replay: dict[str, list[ReplayRun]]
    quality: Quality
    capacity: Quality
    coexist: Coexist
    seconds: int
    failed: list[str]
    same_logits: dict[str, float | bool]
    worse: list[str]


RESULTS = TypeAdapter(Results)


@contextlib.contextmanager
def _deferred_signals() -> Generator[None]:
    """Delay interrupts until the server has a cleanup owner or has stopped."""
    got: list[int] = []

    def defer(signum: int, _frame: object) -> None:
        got.append(signum)

    previous = {s: signal.signal(s, defer) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
    if got:
        raise KeyboardInterrupt(signal.Signals(got[0]).name)


class Server:
    """`just serve-<model>` in its own session; stopping it frees the device and the port."""

    def __init__(self, model: str, args: list[str], log: Path, port: int):
        self.url = f"http://127.0.0.1:{port}"
        busy(port)
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "PORT": str(port)}
        self.log = log
        with log.open("w") as output:
            self.proc = subprocess.Popen(  # noqa: S603 - our own recipe
                ["just", f"serve-{model}", *args],  # noqa: S607
                cwd=ROOT,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def wait(self) -> float:
        t0 = time.perf_counter()
        beat = t0 + HEARTBEAT
        while time.perf_counter() - t0 < START_TIMEOUT:
            if not self.alive():
                raise RuntimeError("the server exited:\n" + "\n".join(self.tail(20)))
            try:
                httpx.get(f"{self.url}/health", timeout=2).raise_for_status()
            except httpx.HTTPError:
                time.sleep(1)
            else:
                return time.perf_counter() - t0
            if time.perf_counter() >= beat:
                beat += HEARTBEAT
                last = (self.tail(1) or [""])[0][:160]
                print(f"serve: {beat - t0 - HEARTBEAT:.0f} s, log: {last}", flush=True)
        raise TimeoutError(f"the server was not ready after {START_TIMEOUT} s")

    def tail(self, n: int) -> list[str]:
        return self.log.read_text(errors="replace").splitlines()[-n:]

    def alive(self) -> bool:
        return self.proc.poll() is None

    def dump_stacks(self) -> None:
        """Ask EngineCore to print its Python stacks into the log, if its worker offers it
        (vllm-tenstorrent's `install_stack_dumps`); SIGUSR1 would kill one that does not."""
        if "to print its stacks" not in self.log.read_text(errors="replace"):
            return
        for pid in self.matching(b"EngineCore"):
            if _signal(pid, signal.SIGUSR1):
                time.sleep(2)

    def matching(self, command: bytes) -> Generator[int]:
        for pid in self.pids():
            try:
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
            except OSError:
                continue
            if command in cmd.replace(b"\0", b" "):
                yield pid

    def pids(self) -> list[int]:
        out = subprocess.run(  # noqa: S603
            ["pgrep", "-s", str(self.proc.pid)],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        return [int(p) for p in out.split()]

    @_deferred_signals()
    def stop(self, timeout: float = 180) -> None:
        """Stop the server; longer than vLLM's 120 s cleanup window, so that vLLM, not this,
        decides when EngineCore gets killed. Ctrl-C and SIGTERM wait until it returns."""
        # SIGTERM to the vllm serve process shuts the engine down in order; the Rust frontend and
        # the just wrapper follow. Signalling them first can leave the engine holding the device.
        sent = False
        for pid in self.matching(b"bin/vllm serve"):
            sent |= _signal(pid, signal.SIGTERM)
        if not sent:
            # vllm serve has not started or has already exited. An orphaned EngineCore closes
            # its mesh on SIGTERM too.
            for pid in self.pids():
                _signal(pid, signal.SIGTERM)
        t0 = time.perf_counter()
        # Reaping `just` matters: as a zombie it would stay in the session's process list.
        while (self.alive() or self.pids()) and time.perf_counter() - t0 < timeout:
            time.sleep(0.5)
        for pid in self.pids():
            _signal(pid, signal.SIGKILL)
        self.proc.wait()


def _signal(pid: int, sig: signal.Signals) -> bool:
    """Send a signal to a process that may have just exited; return whether it was there."""
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return False
    return True


def _interrupt(signum: int, _frame: object) -> None:
    raise KeyboardInterrupt(signal.Signals(signum).name)


@contextlib.contextmanager
def exclusive() -> Generator[None]:
    """Hold the suite lock, or exit if another suite holds it."""
    with LOCK.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"another suite holds {LOCK}; wait for it to finish")
        yield


class Progress:
    """Whether the engine moves, from samples of /metrics."""

    def __init__(self, url: str, stall_after: float):
        self.url = url
        self.stall_after = stall_after
        self.last: Engine | None = None
        self.beat: Engine | None = None  # the sample at the last heartbeat
        self.moved = (
            time.monotonic()
        )  # when the step counter last advanced, or the engine idled

    def sample(self) -> Engine | None:
        try:
            return Engine.model_validate(server_metrics(self.url, timeout=5))
        except httpx.HTTPError:
            return None

    def idle_seconds(self) -> float | None:
        """Seconds since the engine last stepped while requests waited on it; None if the
        metrics did not answer."""
        now = time.monotonic()
        got = self.sample()
        if got is None:
            return None
        if not got.busy or self.last is None or got.steps != self.last.steps:
            self.moved = now
        self.last = got
        return now - self.moved

    def line(self) -> str:
        """The state since the last heartbeat."""
        now, before = self.last, self.beat or self.last
        self.beat = now
        if now is None or before is None:
            return "no metrics"
        idle = time.monotonic() - self.moved
        return (
            f"{now.running:.0f} running, {now.waiting:.0f} waiting, "
            f"{now.steps - before.steps:.0f} engine steps and "
            f"{now.generated - before.generated:.0f} tokens out since the last line"
            + (f", no step for {idle:.0f} s" if idle >= HEARTBEAT else "")
        )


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
        self.results: Results = {
            "tier": tier,
            "commit": git(src, "rev-parse", "HEAD"),
            "dirty": bool(git(src, "status", "--porcelain", "--untracked-files=no")),
            "steps": {},
        }
        self.failed: list[str] = []
        self.server: Server | None = None
        self.progress: Progress | None = None

    def run(self, name: str, *argv: str) -> str:
        """Run Python with `argv`, one of our scripts or pytest. Its output goes to <name>.txt
        as it arrives, and its standard output to the console too; returns the standard
        output."""
        t0 = time.perf_counter()
        stdout: list[str] = []
        with (self.out / f"{name}.txt").open("w") as log:
            proc = subprocess.Popen(  # noqa: S603 - our own scripts
                [sys.executable, "-u", *argv],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                cwd=ROOT,
            )
            lock = threading.Lock()
            pumps = [
                threading.Thread(
                    target=_pump, args=(proc.stdout, log, lock, name, stdout)
                ),
                threading.Thread(
                    target=_pump, args=(proc.stderr, log, lock, None, None)
                ),
            ]
            for p in pumps:
                p.start()
            try:
                reason = self.watch(name, proc, t0)
            except BaseException:
                # On Ctrl-C, end the step's requests now. Otherwise the server drains them
                # for --shutdown-timeout and then kills the engine before it closes the mesh.
                proc.kill()
                raise
            finally:
                # Reap the step and drain its pipes while the log is still open.
                proc.wait()
                for p in pumps:
                    p.join()
        code = proc.returncode if reason is None else -1
        seconds = round(time.perf_counter() - t0, 1)
        self.results["steps"][name] = {"exit": code, "seconds": seconds}
        if reason:
            self.results["steps"][name]["reason"] = reason
        print(
            f"{name}: exit {code} in {seconds:.0f} s{f' ({reason})' if reason else ''}",
            flush=True,
        )
        if code:
            self.failed.append(name)
        return "".join(stdout)

    def watch(self, name: str, proc: subprocess.Popen[str], t0: float) -> str | None:
        """Wait for a step, with a heartbeat; stop it and return why if it times out, the
        engine stalls or the server exits."""
        beat = t0 + HEARTBEAT
        if self.progress:
            self.progress.idle_seconds()
            self.progress.beat = self.progress.last
        while True:
            try:
                proc.wait(timeout=POLL)
            except subprocess.TimeoutExpired:
                pass
            else:
                return None
            now = time.perf_counter()
            reason = None
            if now - t0 > STEP_TIMEOUT:
                reason = f"no exit after {STEP_TIMEOUT} s"
            elif self.server and not self.server.alive():
                reason = "the server exited"
            elif self.progress:
                idle = self.progress.idle_seconds()
                if idle is not None and idle > self.progress.stall_after:
                    reason = f"stalled: no engine step for {idle:.0f} s"
            if reason:
                print(f"{name}: {reason}; stopping it", flush=True)
                if self.server:
                    if reason.startswith("stalled"):
                        self.server.dump_stacks()
                    print(
                        "\n".join("  server| " + x for x in self.server.tail(30)),
                        flush=True,
                    )
                proc.kill()
                return reason
            if now >= beat:
                beat += HEARTBEAT
                state = self.progress.line() if self.progress else "running"
                print(f"{name}: {now - t0:.0f} s, {state}", flush=True)

    def run_json[T](self, name: str, schema: TypeAdapter[T], *argv: str) -> T | None:
        path = self.out / f"{name}.json"
        self.run(name, *argv, "--out", str(path))
        return schema.validate_json(path.read_bytes()) if path.exists() else None

    def kl(self, texts: dict[str, list[str]]) -> None:
        busy()
        for text, widths in texts.items():
            result = self.run_json(
                f"kl-{text}",
                KL_BY_WIDTH,
                script("accuracy/qwen4_kl.py"),
                "device",
                str(KL_TEXTS / f"{text}.pt"),
                "--widths",
                *widths,
                "--save",
                str(self.out / f"logits-{text}.pt"),
            )
            if result is not None:
                self.results.setdefault("kl", {})[text] = result

    def gemma_kl(self, offsets: list[str]) -> None:
        busy()
        result = self.run_json(
            "kl-gemma",
            COMPARE,
            script("accuracy/compare.py"),
            "--decode-steps",
            "64",
            "--offsets",
            *offsets,
        )
        if result is not None:
            rows = result["rows"]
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
        rows = self.run_json(
            "decode-gemma", DECODE, script("bench/decode.py"), "--batches", "1", "4"
        )
        if rows is not None:
            self.results["decode"] = {
                f"b{r['batch']}-{r['mode']}": r["mean_ms"] for r in rows
            }
            self.results["decode_tokens"] = [r["tokens"] for r in rows]

    def serve_check(self, url: str, model: str, checks: list[str]) -> None:
        text = self.run(
            "serve_check",
            *("-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "-m", "server"),
            *("--serve-url", url, "--serve-model", model),
            *(f"tests/serve/test_serve.py::test_{check}" for check in checks),
        )
        self.results["serve_check"] = (text.strip().splitlines() or ["no output"])[-1]

    def replay(self, url: str, session: str, run: int) -> None:
        result = self.run_json(
            f"replay-{session}-{run}",
            REPLAY,
            script("serve/replay.py"),
            script(f"serve/sessions/pi-{session}.jsonl.gz"),
            "--url",
            f"{url}/v1/chat/completions",
        )
        if result is None:
            return
        rows = result["requests"]
        totals = Totals(rows)
        self.results.setdefault("replay", {}).setdefault(session, []).append(
            {
                "overall_tok_s": round(totals.overall_tok_s, 2),
                "decode_tok_s": round(totals.decode_tok_s, 2),
                "ttft_s": round(totals.ttft, 2),
                "kept": sum(r["kept"] is not False for r in rows),
            }
        )

    def quality(
        self, url: str, name: Literal["quality", "capacity"], *args: str
    ) -> None:
        q = self.run_json(
            name, QUALITY, script("serve/quality.py"), "--url", url, *args
        )
        if q is not None:
            q.get("retrieval", {}).pop("rows", None)
            self.results[name] = q

    def coexist(self, url: str) -> None:
        result = self.run_json(
            "coexist", COEXIST, script("serve/coexist.py"), "--url", url
        )
        if result is not None:
            self.results["coexist"] = result


def script(path: str) -> str:
    return str(SCRIPTS / path)


def _pump(
    stream: Iterable[str],
    log: TextIO,
    lock: threading.Lock,
    name: str | None,
    keep: list[str] | None,
) -> None:
    """Copy a step's output to its log as it arrives; standard output also to the console."""
    for line in stream:
        with lock:
            log.write(line)
            log.flush()
            if name is not None:
                print(f"  {name}| {line}", end="", flush=True)
        if keep is not None:
            keep.append(line)


def git(where: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=where,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def metrics(results: Results) -> dict[str, float]:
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
    for name, q in (
        ("quality", results.get("quality", Quality())),
        ("capacity", results.get("capacity", Quality())),
    ):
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


def compare(results: Results, base: Results, tier: str) -> list[str]:
    new_m, base_m = metrics(results), metrics(base)
    worse = []
    print(f"\n{'metric':42} {'baseline':>10} {'this run':>10}")
    for key in sorted(new_m.keys() & base_m.keys()):
        v = verdict(key, base_m[key], new_m[key], tier)
        if v:
            worse.append(key)
        print(f"{key:42} {base_m[key]:10.4g} {new_m[key]:10.4g} {v}")
    return worse


def same_logits(
    out: Path, base: Path, results: Results, base_results: Results
) -> tuple[dict[str, float | bool], dict[str, str]]:
    """Compare saved logits and report why any existing output was skipped."""
    found: dict[str, float | bool] = {}
    skipped: dict[str, str] = {}
    for key in ("kl_rows", "decode_tokens"):
        if key in results and key in base_results:
            found[key] = results[key] == base_results[key]
    for path in sorted(out.glob("logits-*.pt")):
        text = path.stem.removeprefix("logits-")
        other = base / path.name
        if not other.exists():
            skipped[text] = f"missing baseline {path.name}"
            continue
        # qwen4_kl.py saves the logits of the first width it runs
        mine = list(results.get("kl", {}).get(text, {}))[:1]
        theirs = list(base_results.get("kl", {}).get(text, {}))[:1]
        if mine != theirs:
            skipped[text] = "saved widths differ"
            continue
        a, b = torch.load(other), torch.load(path)
        if len(a) != len(b) or any(
            not torch.equal(x["ids"], y["ids"]) for x, y in zip(a, b, strict=True)
        ):
            skipped[text] = "saved token IDs differ"
            continue
        p = torch.cat([x["logits"] for x in a])
        q = torch.cat([y["logits"] for y in b])
        found[text] = row_kl(p, q).max().item()
    return found, skipped


def kl_regressed(
    logits: dict[str, float | bool], skipped: dict[str, str], *, require_short: bool
) -> bool:
    if require_short and "short" not in logits:
        reason = skipped.get("short", "missing output logits-short.pt")
        print(f"short logits not compared: {reason}", file=sys.stderr)
        return True
    return any(
        v is False or (not isinstance(v, bool) and v != 0) for v in logits.values()
    )


def server_steps(suite: Suite, url: str, model: str, tier: str) -> None:
    checks = ["raw", "arrival", "cancel", "prefix", "seeded", "isolation"]
    if model == "qwen4":
        checks.append("recompute")
        if tier != "full":
            checks.remove("arrival")
    suite.serve_check(url, model, checks)
    if model == "gemma4":
        return
    if tier == "full":
        suite.quality(url, "quality")
        for run in (1, 2, 3):
            for session in ("fix-bug", "explain"):
                suite.replay(url, session, run)
    else:
        suite.replay(url, "fix-bug", 1)
    if tier in LONG_TIERS:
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


def serve(suite: Suite, args: argparse.Namespace) -> None:
    server = None
    try:
        with _deferred_signals():
            server = Server(
                args.model, args.serve_args, args.out / "server.log", args.port
            )
        suite.results["steps"]["serve"] = {
            "exit": 0,
            "seconds": round(server.wait(), 1),
        }
        suite.server = server
        suite.progress = Progress(server.url, args.stall_after)
        server_steps(suite, server.url, args.model, args.tier)
    except (RuntimeError, TimeoutError) as error:
        print(error, file=sys.stderr)
        suite.failed.append("serve")
    finally:
        suite.server = suite.progress = None
        if server is not None:
            t0 = time.perf_counter()
            server.stop()
            suite.results["steps"]["stop"] = {
                "exit": 0,
                "seconds": round(time.perf_counter() - t0, 1),
            }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tier", choices=["kl", "quick", "long", "full"])
    ap.add_argument("--model", choices=["qwen4", "gemma4"], default="qwen4")
    ap.add_argument("out", type=Path)
    ap.add_argument("--baseline", type=Path, help="an earlier run's directory")
    ap.add_argument(
        "--keep-logits",
        action="store_true",
        help="keep duplicate Qwen4 logits to reuse this run as a baseline",
    )
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument(
        "--stall-after",
        type=float,
        default=STALL_AFTER,
        help="seconds without an engine step, while requests wait on it, that stop a step",
    )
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
        for text in ("short", "long") if args.tier in LONG_TIERS else ("short",):
            if not (args.baseline / f"logits-{text}.pt").is_file():
                ap.error(
                    f"missing baseline logits-{text}.pt. Use the original baseline or rerun with --keep-logits"
                )
    return args


def main() -> None:
    args = parse_args()
    # A CI timeout or `kill` sends SIGTERM; stop the step and the server as Ctrl-C does.
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        with exclusive():
            _main(args)
    finally:
        signal.signal(signal.SIGTERM, previous)


def _main(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    if args.src:
        # The server and the KL step import tt_models from here before the editable install.
        paths = [str(args.src.resolve() / "src"), os.environ.get("PYTHONPATH")]
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    suite = Suite(args.out, args.tier, args.src or ROOT)
    suite.results["serve_args"] = args.serve_args
    suite.results["pythonpath"] = os.environ.get("PYTHONPATH", "")
    t0 = time.perf_counter()
    long = args.tier in LONG_TIERS
    gemma = args.model == "gemma4"
    suite.results["model"] = args.model
    if gemma:
        if not args.no_kl:
            suite.gemma_kl(["0", "1024", "2048", "3072"] if long else ["0", "1024"])
        if args.tier != "kl":
            suite.gemma_decode()
    elif not args.no_kl:
        suite.kl(
            {"short": ["4", "1", "2", "8"], "long": ["4"]} if long else {"short": ["4"]}
        )
    if args.tier != "kl":
        serve(suite, args)
    suite.results["seconds"] = round(time.perf_counter() - t0)
    suite.results["failed"] = suite.failed
    worse: list[str] = []
    if args.baseline:
        base = RESULTS.validate_json((args.baseline / "results.json").read_bytes())
        worse = compare(suite.results, base, args.tier)
        logits, skipped = same_logits(args.out, args.baseline, suite.results, base)
        suite.results["same_logits"] = logits
        if args.tier == "kl" and kl_regressed(
            logits, skipped, require_short=not gemma and not args.no_kl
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

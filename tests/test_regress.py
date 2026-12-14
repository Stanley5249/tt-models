from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, override
from unittest.mock import Mock

import pytest
import suite
import torch
from serve.api import Engine

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import TextIO


DATA = Path(__file__).parent / "data"


def run(kl: float, tok_s: list[float], facts: int) -> suite.Results:
    replay = {"ttft_s": 12.2, "kept": 21}
    seed = {"mean_tokens": 2400}
    return suite.RESULTS.validate_python(
        {
            "kl": {"short": {"4": {"kl": kl, "top1": 0.89, "positions": 337}}},
            "replay": {
                "fix-bug": [
                    {"overall_tok_s": t, "decode_tok_s": t, **replay} for t in tok_s
                ]
            },
            "quality": {
                "retrieval": {
                    "32768": {
                        "facts": facts,
                        "chains": 16,
                        "of": [150, 18],
                        "first_s": 30.0,
                    },
                    "seconds": 9,
                },
                "math": {
                    "of": 24,
                    "mean_correct": 22.5,
                    "seeds": {
                        "0": {"correct": 23, **seed},
                        "1": {"correct": 22, **seed},
                    },
                    "seconds": 600,
                },
                "coding": {"passed": 9, "of": 10},
            },
        }
    )


def test_a_quick_run_from_main_loads_as_a_baseline():
    base = suite.RESULTS.validate_json((DATA / "results-qwen4-quick.json").read_bytes())
    assert suite.metrics(base)["kl.short.w4"] == base["kl"]["short"]["4"]["kl"]
    assert suite.compare(base, base, "quick") == []


def test_metrics_take_replay_medians_and_skip_timings():
    m = suite.metrics(run(0.0648, [83.0, 88.0, 84.0], 143))
    assert m["replay.fix-bug.overall_tok_s"] == 84.0
    assert m["quality.retrieval.32768.facts"] == 143
    assert m["quality.math"] == 22.5
    assert not any("seconds" in k for k in m)


def test_compare_flags_only_changes_beyond_tolerance():
    base = run(0.0648, [84.0], 143)
    assert suite.compare(run(0.0650, [82.0], 142), base, "quick") == []
    worse = suite.compare(run(0.0670, [80.0], 141), base, "quick")
    assert worse == [
        "kl.short.w4",
        "quality.retrieval.32768.facts",
        "replay.fix-bug.decode_tok_s",
        "replay.fix-bug.overall_tok_s",
    ]


@pytest.mark.parametrize(
    ("mode", "keep"),
    [
        ("identical", False),
        ("keep", True),
        ("failed", True),
        ("changed", True),
        ("shifted", True),
    ],
)
def test_qwen4_logit_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, keep: bool
):
    base = tmp_path / "base"
    out = tmp_path / "candidate"

    def fake_kl(self: suite.Suite, texts: dict[str, list[str]]) -> None:
        assert texts == {"short": ["4"]}
        self.results.update(run(0.0648, [83.0], 143))
        values = [1.0, 2.0]
        if self.out == out:
            if mode == "failed":
                self.failed.append("kl-short")
            elif mode == "changed":
                values = [2.0, 1.0]
            elif mode == "shifted":
                values = [2.0, 3.0]
        torch.save(
            [{"ids": torch.tensor([1]), "logits": torch.tensor([values])}],
            self.out / "logits-short.pt",
        )

    monkeypatch.setattr(suite.Suite, "kl", fake_kl)
    monkeypatch.setattr(suite, "LOCK", tmp_path / "lock")
    monkeypatch.setattr(sys, "argv", ["suite.py", "kl", str(base)])
    suite.main()
    args = ["suite.py", "kl", str(out), "--baseline", str(base)]
    if mode == "keep":
        args.append("--keep-logits")
    monkeypatch.setattr(sys, "argv", args)
    if mode in {"changed", "failed"}:
        with pytest.raises(SystemExit, match="1"):
            suite.main()
    else:
        suite.main()
    assert (base / "logits-short.pt").exists()
    assert (out / "logits-short.pt").exists() == keep
    assert "short" in json.loads((out / "results.json").read_text())["same_logits"]


def test_reject_stale_output_and_incomplete_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    old = tmp_path / "results.json"
    old.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["suite.py", "kl", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        suite.main()
    assert old.read_text() == "{}"
    monkeypatch.setattr(
        sys,
        "argv",
        ["suite.py", "kl", str(tmp_path / "new"), "--baseline", str(tmp_path)],
    )
    with pytest.raises(SystemExit, match="2"):
        suite.main()
    assert not (tmp_path / "new").exists()


class FakeEngine:
    """A /metrics endpoint whose step counter advances on each scrape while `moving`. A moving
    engine creates `done` after `GATE_SCRAPES` scrapes, which lets the client finish."""

    GATE_SCRAPES = 8  # 8 polls of 0.05 s outlast a 0.2 s heartbeat

    def __init__(self, moving: bool, done: Path):
        import http.server
        import threading

        engine = self
        self.steps = 0
        self.moving = moving

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if engine.moving:
                    engine.steps += 1
                    if engine.steps == FakeEngine.GATE_SCRAPES:
                        done.touch()
                body = (
                    "# HELP vllm:num_requests_running running\n"
                    'vllm:num_requests_running{engine="0"} 1.0\n'
                    'vllm:num_requests_waiting{engine="0"} 0.0\n'
                    'vllm:num_requests_waiting_by_reason{engine="0",reason="capacity"} 5.0\n'
                    f'vllm:iteration_tokens_total_count{{engine="0"}} {engine.steps}.0\n'
                    'vllm:generation_tokens_total{engine="0"} 10.0\n'
                ).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            @override
            def log_message(self, format: str, *args: object) -> None:
                pass

        self.http = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.mark.parametrize("moving", [True, False])
def test_step_stops_only_when_the_engine_stalls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    moving: bool,
):
    # The client ends only when a moving engine lets it, so the stalled case cannot finish
    # first; the 30 s bound turns a missed stall into a failure instead of a hang.
    done = tmp_path / "done"
    (tmp_path / "client.py").write_text(
        "import pathlib, sys, time\nprint('first', flush=True)\n"
        "print('to stderr', file=sys.stderr, flush=True)\n"
        f"end = time.monotonic() + 30\n"
        f"while not pathlib.Path({str(done)!r}).exists() and time.monotonic() < end:\n"
        "    time.sleep(0.01)\n"
        "print('done')\n"
    )
    monkeypatch.setattr(suite, "SCRIPTS", tmp_path)
    monkeypatch.setattr(suite, "POLL", 0.05)
    monkeypatch.setattr(suite, "HEARTBEAT", 0.2)
    monkeypatch.setattr(suite, "git", Mock(return_value=""))
    engine = FakeEngine(moving, done)
    s = suite.Suite(tmp_path, "quick", tmp_path)
    s.progress = suite.Progress(engine.url, stall_after=0.5)
    try:
        out = s.run("client", "client.py")
    finally:
        engine.http.shutdown()
        engine.http.server_close()
    step = s.results["steps"]["client"]
    console = capsys.readouterr().out
    log = (tmp_path / "client.txt").read_text()
    assert "  client| first" in console
    assert "to stderr" in log
    assert "to stderr" not in console
    assert "1 running, 0 waiting" in console
    if moving:
        assert step["exit"] == 0
        assert out == "first\ndone\n"
        assert s.failed == []
    else:
        assert step["exit"] == -1
        assert step["reason"].startswith("stalled: no engine step for")
        assert "done" not in log
        assert s.failed == ["client"]


def test_progress_ignores_an_idle_engine(monkeypatch: pytest.MonkeyPatch):
    p = suite.Progress("http://unused", stall_after=0.1)
    monkeypatch.setattr(p, "sample", lambda: Engine(steps=3))
    p.moved -= 10
    idle = p.idle_seconds()
    assert idle is not None
    assert idle < 0.1
    monkeypatch.setattr(p, "sample", lambda: None)
    assert p.idle_seconds() is None


def test_step_stops_when_the_server_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A SIGBUS or engine death ends the server; its clients stop at once, not after the
    step timeout."""
    (tmp_path / "client.py").write_text("import time\ntime.sleep(60)\n")
    log = tmp_path / "server.log"
    log.write_text("Fatal Python error: Bus error\n")
    monkeypatch.setattr(suite, "SCRIPTS", tmp_path)
    monkeypatch.setattr(suite, "POLL", 0.05)
    monkeypatch.setattr(suite, "git", Mock(return_value=""))

    server = Mock(spec=suite.Server)
    server.alive.return_value = False
    server.tail.return_value = log.read_text().splitlines()
    s = suite.Suite(tmp_path, "quick", tmp_path)
    s.server = server
    t0 = __import__("time").perf_counter()
    s.run("client", "client.py")
    assert __import__("time").perf_counter() - t0 < 10
    assert s.results["steps"]["client"]["reason"] == "the server exited"
    assert s.failed == ["client"]


def test_an_interrupted_suite_stops_its_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Ctrl-C while output is still pending kills the step, reaps it and keeps the output."""
    # Exits on its own, so a missing kill fails the test instead of hanging it.
    (tmp_path / "client.py").write_text(
        "import sys, time\nsys.stdout.write('first\\nsecond\\n')\nsys.stdout.flush()\n"
        "time.sleep(10)\n"
    )
    monkeypatch.setattr(suite, "SCRIPTS", tmp_path)
    monkeypatch.setattr(suite, "git", Mock(return_value=""))
    logged_first, killed = threading.Event(), threading.Event()
    started: list[subprocess.Popen[str]] = []
    pump = suite._pump

    def slow_pump(
        stream: Iterable[str],
        log: TextIO,
        lock: threading.Lock,
        name: str | None,
        keep: list[str] | None,
    ) -> None:
        def lines():
            for i, line in enumerate(stream):
                if name is not None and i == 1:
                    # "first" is in the log; hold "second" until the step is killed
                    logged_first.set()
                    killed.wait(timeout=10)
                yield line

        pump(lines(), log, lock, name, keep)

    def interrupt(
        _self: suite.Suite, _name: str, proc: subprocess.Popen[str], *_: float
    ) -> None:
        started.append(proc)
        kill = proc.kill

        def kill_and_signal() -> None:
            kill()
            killed.set()

        monkeypatch.setattr(proc, "kill", kill_and_signal)
        assert logged_first.wait(timeout=10)
        raise KeyboardInterrupt

    monkeypatch.setattr(suite, "_pump", slow_pump)
    monkeypatch.setattr(suite.Suite, "watch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        suite.Suite(tmp_path, "quick", tmp_path).run("client", "client.py")
    assert killed.is_set()
    assert started[0].returncode is not None  # reaped by run, not by this test
    assert started[0].returncode != 0
    assert (tmp_path / "client.txt").read_text() == "first\nsecond\n"


def test_signals_wait_for_the_server_to_stop():
    """Ctrl-C or SIGTERM while the server stops waits for the stop, then interrupts once."""
    stopped: list[bool] = []

    def stop() -> None:
        with suite._deferred_signals():
            signal.raise_signal(signal.SIGTERM)
            signal.raise_signal(signal.SIGINT)
            stopped.append(True)

    with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
        stop()
    assert stopped
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_stop_tolerates_processes_that_already_exited(monkeypatch: pytest.MonkeyPatch):
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    server = object.__new__(suite.Server)
    server.proc = gone
    monkeypatch.setattr(server, "pids", Mock(return_value=[gone.pid]))
    server._stop(timeout=0)


def test_interrupt_during_launch_stops_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    stopped = Mock()

    def launch(*_args):
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(suite.Server, "__init__", launch)
    monkeypatch.setattr(suite.Server, "stop", stopped)
    args = argparse.Namespace(model="qwen4", serve_args=[], out=tmp_path, port=8000)
    with pytest.raises(KeyboardInterrupt):
        suite.serve(suite.Suite(tmp_path, "quick", suite.ROOT), args, full=False)
    stopped.assert_called_once()


def test_a_second_suite_does_not_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(suite, "LOCK", tmp_path / "lock")
    with suite.exclusive(), pytest.raises(SystemExit, match="another suite"):  # noqa: SIM117
        with suite.exclusive():
            pass
    with suite.exclusive():
        pass

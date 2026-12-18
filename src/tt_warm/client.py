"""The client side: start a worker, send it commands, and replace it when it dies."""

import fcntl
import json
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tt_warm import hang
from tt_warm.deadline import GRACE

# Installed packages read these when they are imported, and they stay imported.
PREFIXES = (
    "TT_",
    "TTNN_",
    "VLLM_",
    "HF_",
    "HUGGINGFACE_",
    "TRANSFORMERS_",
    "TOKENIZERS_",
    "TORCH_",
    "LD_",
    "OMP_",
    "MKL_",
    "OPENBLAS_",
    "ARCH_NAME",
    "PYTHON",
    "HOME",
    "XDG_",
)
# Seconds without an answer, after which a worker counts as hung. A TTNN call may keep Python's lock while it works.
SILENT = 300
PER_RUN = ("TT_SCOPE_", "TT_WARM_")


def say(text: str) -> None:
    """Tell the user something apart from the output of the command."""
    sys.stderr.write(f"tt-warm: {text}\n")


def home() -> Path:
    """Where the worker's socket, lock and log are. There is one card, so there is one worker."""
    # Only the user may reach these folders. Whoever reaches the socket can run code.
    private = os.environ.get("XDG_RUNTIME_DIR") or Path.home() / ".cache"
    path = Path(private) / "tt-warm"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def identity() -> str:
    """What a process reads only when it starts. A command with another one needs a new worker."""
    if known := os.environ.get("TT_WARM_IDENTITY"):
        return known
    env = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(PREFIXES)
        and not k.startswith(PER_RUN)
        and k != "PYTHONPATH"  # set for each command
    }
    return json.dumps([sys.executable, env], sort_keys=True)


def connect() -> socket.socket | None:
    """Reach the worker, if there is one."""
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.connect(str(home() / "socket"))
    except OSError:
        return None
    return client


def ask(
    message: dict[str, Any], client: socket.socket, files: tuple[int, ...] = ()
) -> Iterator[Any]:
    """Send one message now and return the answers. They stop early when the worker ends."""
    data = json.dumps(message).encode() + b"\n"
    sent = socket.send_fds(client, [data], files) if files else 0
    client.sendall(data[sent:])
    return _answers(client)


def _answers(client: socket.socket) -> Iterator[Any]:
    answer = b""
    while True:
        while b"\n" not in answer:
            try:
                more = client.recv(1 << 16)
            except ConnectionResetError:
                return
            if not more:
                return
            answer += more
        line, _, answer = answer.partition(b"\n")
        yield json.loads(line)


def users() -> dict[int, str]:
    """Processes that have a card open, of all users."""
    found: dict[int, str] = {}
    for file in Path("/proc/driver/tenstorrent").glob("*/pids"):
        for pid in file.read_text().split():
            try:
                command = Path(f"/proc/{pid}/cmdline").read_bytes()
            except OSError:
                command = b"?"
            found[int(pid)] = command.replace(b"\0", b" ").decode(errors="replace")
    return found


def kill(client: socket.socket) -> None:
    """End the worker of a connection at once. A worker in a hung TTNN call cannot end itself."""
    peer = client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    pid = struct.unpack("3i", peer)[0]
    # The worker may have ended and its number gone to another program.
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return
    if pid > 0 and b"tt_warm.worker" in command:
        os.kill(pid, signal.SIGKILL)


def check() -> None:
    """Kill a worker that does not answer. A busy one still does."""
    if client := connect():
        client.settimeout(SILENT)
        try:
            next(ask({"do": "status"}, client), None)
        except TimeoutError:
            say(f"the worker did not answer for {SILENT} s, so end it")
            kill(client)


def stop() -> None:
    """End the worker after the commands that wait for it."""
    check()
    pid = home() / "pid"
    if client := connect():
        next(ask({"do": "stop"}, client), None)
    while pid.exists() and alive(pid.read_text()):
        time.sleep(0.05)


def alive(pid: str) -> bool:
    """Whether a process runs. One that ended stays a zombie while its parent, maybe us, ignores it."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
        # The first thread can end before the others, which still hold the card.
        return state != "Z" or len(list(Path(f"/proc/{pid}/task").iterdir())) > 1
    except OSError:
        return False


def reset() -> None:
    """Reset the card and wait until its chips answer."""
    # tt-smi looks for the chips too early after some resets and fails, though the reset worked.
    for command in (["tt-smi", "-r"], *[["tt-smi", "-ls"]] * 5):
        done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
        if done.returncode == 0:
            return
        time.sleep(3)
    sys.exit(
        f"tt-warm: the card does not answer after a reset:\n{done.stdout[-2000:]}{done.stderr[-2000:]}"
    )


def status() -> Any:
    """What the worker runs, or None without a worker."""
    check()
    client = connect()
    return next(ask({"do": "status"}, client), None) if client else None


def worker() -> socket.socket:
    """Connect to a worker that fits this environment, and start it if needed."""
    with (home() / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        wanted = home() / "identity"
        check()
        client = connect()
        if client and wanted.read_text() == identity():
            return client
        if client:
            client.close()
        stop()
        if busy := users():
            names = "\n".join(f"  {pid} {command}" for pid, command in busy.items())
            sys.exit(f"tt-warm: another process uses the card:\n{names}")
        wanted.write_text(identity(), newline="\n")
        if (home() / "open").exists():
            # The last worker died with the card open, so the card may hang.
            say("the last worker did not close the card, so reset it")
            reset()
            (home() / "open").unlink()
        with (home() / "log").open("a") as log:
            process = subprocess.Popen(  # noqa: S603
                [sys.executable, "-P", "-m", "tt_warm.worker", str(home() / "socket")],
                # The worker is the installed tt_warm, not the copy in a tree that the first command names.
                env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
                | hang_env(),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                cwd="/",
            )
        (home() / "pid").write_text(str(process.pid), newline="\n")
        while not (client := connect()):
            if process.poll() is not None:
                sys.exit(f"tt-warm: the worker did not start, see {home() / 'log'}")
            time.sleep(0.02)
        return client


def hang_env() -> dict[str, str]:
    """What tt-metal reads at start to report a hung program, see `tt_warm.hang`. Each run sets its own limit."""
    env = {
        "TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE": hang.command(home() / "hang")
    }
    # Without a limit at start, the first wait may not watch for progress.
    env.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", str(hang.SECONDS))
    return {k: os.environ.get(k, v) for k, v in env.items()}


LATE = 124  # the exit code of a command that its time limit ended, as for `timeout`


def run(
    argv: list[str],
    timeout: float | None = None,
    env: dict[str, str] | None = None,
    files: tuple[int, int, int] = (0, 1, 2),
) -> int:
    """Run a command in the worker and return its exit code."""
    # The worker runs each command in the command's environment, and tt-metal reads its own at the first open.
    env = dict(os.environ) | hang_env() | (env or {})
    message = {"do": "run", "argv": argv, "cwd": str(Path.cwd()), "env": env}
    answer: dict[str, Any] = {}
    for _ in range(5):  # a worker that cannot start dies every time
        client = worker()
        answers = ask(message, client, files)
        # The first answer comes when it is our turn. Until then, a worker that dies is not our fault.
        while not select.select([client], [], [], SILENT)[0]:
            check()  # the command before ours may hang
        answer = next(answers, {})
        if "again" in answer:
            say(f"{answer['again']} changed, so a new worker starts")
        if "begin" not in answer:
            client.close()
            continue
        # Closing our side interrupts the command.
        late = threading.Timer(timeout or 0, client.shutdown, [socket.SHUT_WR])
        dead = threading.Timer((timeout or 0) + GRACE + 2, kill, [client])
        if timeout:
            late.start()
            dead.start()
        try:
            died = {"code": 70, "problem": f"the worker died, see {home() / 'log'}"}
            answer = next(answers, died)
            if timeout and late.finished.is_set():
                answer |= {"code": LATE, "problem": f"no end after {timeout:g} s"}
        except KeyboardInterrupt:
            client.shutdown(socket.SHUT_WR)
            client.settimeout(GRACE + 2)
            try:
                while client.recv(1 << 16):
                    pass
            except TimeoutError:
                kill(client)
            raise
        finally:
            late.cancel()
            dead.cancel()
            client.close()
        break
    else:
        sys.exit(f"tt-warm: no worker stays alive, see {home() / 'log'}")
    note = answer["problem"]
    if not note:
        note = (
            f"{answer['seconds']} s and {answer['cleanup']} s of cleanup, "
            f"reused {answer['weights_reused']} weights and loaded {answer['weights_loaded']}"
        )
    os.write(files[2], f"tt-warm: {note}\n".encode())  # `files` may be a log
    return int(answer["code"])

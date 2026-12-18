"""The process that stays alive, holds the card and runs one command after another.

Every command runs as `python` would run it: in the main thread, with its own arguments, environment, folder, output
and source files. Installed packages stay imported. Modules from source trees do not, so edits always count.
"""

import contextlib
import json
import os
import queue
import signal
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tt_warm import CorruptError, deadline, hang
from tt_warm.client import users

IDLE = float(os.environ.get("TT_WARM_IDLE_SECONDS", "900"))


@dataclass
class Job:
    """A command that a client sent, with its terminal."""

    request: dict[str, Any]
    files: list[int]
    client: socket.socket
    gone: threading.Event = field(default_factory=threading.Event)


class Worker:
    """Accept commands and run them in order."""

    def __init__(self, address: Path) -> None:
        """Listen before the slow imports, so that clients can wait in line."""
        self.address = address
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        address.unlink(missing_ok=True)
        self.server.bind(str(address))
        self.server.listen()
        self.jobs: queue.Queue[Job | None] = queue.Queue()
        self.current: Job | None = None
        self.lock = threading.Lock()  # of `current` and the signals to the main thread
        threading.Thread(target=self._accept, name="tt-warm", daemon=True).start()

    # -- clients, in threads of their own ------------------------------------------

    def _accept(self) -> None:
        while True:
            client, _ = self.server.accept()
            threading.Thread(
                target=self._talk, args=(client,), name="tt-warm", daemon=True
            ).start()

    def _talk(self, client: socket.socket) -> None:
        data, files, _, _ = socket.recv_fds(client, 1 << 20, 3)
        while not data.endswith(b"\n"):
            if not (more := client.recv(1 << 20)):
                return
            data += more
        request = json.loads(data)
        if request["do"] == "status":
            now = self.current
            state: dict[str, Any] = {"pid": os.getpid(), "waiting": self.jobs.qsize()}
            state["running"] = now.request["argv"] if now else None
            _send(client, state)
            return
        if request["do"] == "stop":
            self.jobs.put(None)
            return
        job = Job(request, files, client)
        self.jobs.put(job)
        while client.recv(
            1
        ):  # a client says nothing more, so this returns when it is gone
            pass
        job.gone.set()
        with self.lock:
            if self.current is job:
                deadline.start("interrupt")
                signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)

    # -- commands, in the main thread ------------------------------------------------

    def serve(self) -> None:
        """Run commands until nobody sends one for a while."""
        import ttnn  # noqa: F401

        from tt_warm.device import Resident
        from tt_warm.interpreter import Interpreter

        resident = Resident(self.address.with_name("open"))
        resident.install()
        interpreter = Interpreter()
        while True:
            if (job := self._next(resident.others)) is None:
                break
            if change := interpreter.outdated():
                _send(job.client, {"again": change})
                break
            if not self._run(job, resident, interpreter):
                break
        # New clients must start a new worker from here on.
        self.address.unlink(missing_ok=True)
        with deadline.deadline("shut"):
            resident.shut()

    def _next(self, others: set[int]) -> Job | None:
        """The next command, or None when this process should close the card.

        others: processes that used the card before this one opened it, such as a monitor.
        """
        end = time.monotonic() + IDLE
        before: set[int] = set()
        while time.monotonic() < end:
            with contextlib.suppress(queue.Empty):
                return self.jobs.get(timeout=1)
            # Another program waits for the card. One that only looks at it is gone the second time.
            now = set(users()) - others - {os.getpid()}
            if now & before:
                break
            before = now
        return None

    def _interrupt_after_hang(
        self, job: Job, report: Path, started: float, stop: threading.Event
    ) -> None:
        """End a command once a program of it hung: every later wait for the device would time out as well."""
        while not stop.wait(0.2):
            if report.exists() and report.stat().st_mtime >= started:
                with self.lock:
                    if self.current is job:
                        deadline.start("interrupt")
                        signal.pthread_kill(
                            threading.main_thread().ident or 0, signal.SIGINT
                        )
                return

    def _run(self, job: Job, resident: Any, interpreter: Any) -> bool:
        """Run a command. Returns whether this process can run another one."""
        with self.lock:
            if job.gone.is_set():
                return True
            self.current = job
        with contextlib.suppress(OSError):  # the client may be gone
            _send(job.client, {"begin": True})
        begin = time.perf_counter()
        started = time.time()
        resident.begin()
        resident.watch(float(job.request["env"].get("TT_WARM_HANG", hang.SECONDS)))
        report = self.address.with_name("hang") / hang.REPORT
        stop = threading.Event()
        threading.Thread(
            target=self._interrupt_after_hang,
            args=(job, report, started, stop),
            name="tt-warm",
            daemon=True,
        ).start()
        with _terminal(job.files):
            try:
                code = interpreter.run(job.request)
            finally:
                stop.set()
                with self.lock:
                    self.current = None
            # The command has ended, so its cleanup gets its own time.
            deadline.cancel("interrupt")
            deadline.start("cleanup")
            ran = time.perf_counter()
            problem = summary = ""
            if report.exists() and report.stat().st_mtime >= started:
                # The cores still wait, and every wait for them would hang. Only a reset ends them.
                summary = json.loads(report.read_text())["summary"]
                problem, code = f"a program hung, see {report}", code or 1
            else:
                try:
                    interpreter.clean()
                    resident.end()
                except CorruptError as error:
                    problem, code = str(error), 70
                except Exception as error:  # noqa: BLE001, any of them makes this process useless
                    problem = str(error).splitlines()[0]
            deadline.cancel("cleanup")
        if problem:
            problem += ", so the next command gets a new process"
        if summary:
            problem += "\n" + summary
        stats = resident.stats
        answer = {
            "code": code,
            "seconds": round(ran - begin, 2),
            "cleanup": round(time.perf_counter() - ran, 2),
            "mesh_reused": stats.mesh_reused,
            "weights_reused": stats.weights_reused,
            "weights_loaded": stats.weights_loaded,
            "kernels": len(stats.kernels),
            "problem": problem,
        }
        if problem:
            self.address.unlink(missing_ok=True)
        print(job.request["argv"], answer, flush=True)  # in the log
        with contextlib.suppress(OSError):  # the client may be gone
            _send(job.client, answer)
        job.client.close()
        if summary:
            # Closing the mesh would wait for the hung cores. The next worker resets the card.
            os._exit(1)
        return not problem


def _send(client: socket.socket, message: dict[str, Any]) -> None:
    client.sendall(json.dumps(message).encode() + b"\n")


@contextlib.contextmanager
def _terminal(files: list[int]) -> Any:
    """Use a client's input and output for all code of this process, native code too."""
    own = [os.dup(n) for n in range(3)]
    for n, file in enumerate(files):
        os.dup2(file, n)
        os.close(file)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for n, file in enumerate(own):
            os.dup2(file, n)
            os.close(file)


if __name__ == "__main__":
    Worker(Path(sys.argv[1])).serve()

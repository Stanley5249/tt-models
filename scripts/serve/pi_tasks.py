"""Give live Pi agents coding tasks on a local server, and check their work.

    pixi run python scripts/serve/pi_tasks.py --model inkling2
    pixi run python scripts/serve/pi_tasks.py --model inkling2 --agents 4 --repeat 2 --out <file>

Each directory in `tasks` holds the text of a task, the files that the agent starts with, and a check that it
never sees. An agent works in its own copy, in a sandbox that can only write there. Pi picks the sampling, so
results vary between runs.

Speeds come from the times of Pi's events. A request lasts from the start of a turn to the end of the
reply. `overall` divides the output tokens by that time, and `task` adds the time of the tools.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from collections.abc import Iterable

HERE = Path(__file__).parent
TASKS = HERE / "tasks"
CPU_SECONDS = 60  # per process in the sandbox
# Where the sandbox shows its own files, on a file system that nobody else sees.
INSIDE = Path("/tmp")  # noqa: S108


@dataclass
class Result:
    """What one agent did."""

    task: str
    run: int
    passed: bool = False
    note: str = ""
    task_s: float = 0.0
    requests: list[dict[str, float]] = field(default_factory=list)
    tool_calls: int = 0
    tool_errors: int = 0

    def total(self, name: str) -> float:
        return sum(r[name] for r in self.requests)


def sandbox(work: Path, *args: str) -> list[str]:
    """A command that sees the machine read-only, except for `work`, its current directory."""
    return [
        "bwrap",
        *("--ro-bind", "/", "/"),
        *("--dev", "/dev"),
        *("--proc", "/proc"),
        *("--tmpfs", str(INSIDE)),
        *("--bind", str(work), str(INSIDE / "work")),
        *("--bind", str(work.parent / "agent"), str(INSIDE / "agent")),
        *("--chdir", str(INSIDE / "work")),
        "--die-with-parent",
        # A process of the agent may loop forever. Pi itself needs a few seconds.
        *("prlimit", f"--cpu={CPU_SECONDS}"),
        *args,
    ]


def follow(result: Result, stream: Iterable[str], log: TextIO) -> None:
    """Measure the requests from Pi's events as they arrive."""
    start = time.monotonic()
    first = None
    for line in stream:
        now = time.monotonic()
        event = json.loads(line)
        kind = event["type"]
        if kind != "message_update":
            log.write(json.dumps({"at": now, **event}) + "\n")
        if kind == "turn_start":
            start, first = now, None
        elif kind == "message_update" and first is None:
            first = now
        elif kind == "tool_execution_end":
            result.tool_calls += 1
            result.tool_errors += bool(event.get("isError"))
        elif kind == "message_end" and event["message"]["role"] == "assistant":
            message = event["message"]
            usage = message["usage"]
            result.requests.append(
                {
                    "prompt": usage["input"] + usage["cacheRead"],
                    "output": usage["output"],
                    "ttft": (first or now) - start,
                    "total": now - start,
                }
            )
            result.note = message["stopReason"]


def work(task: str, run: int, args: argparse.Namespace, logs: Path) -> Result:
    result = Result(task, run)
    with tempfile.TemporaryDirectory() as scratch:
        repo = Path(scratch) / "work"
        shutil.copytree(TASKS / task / "repo", repo)
        shutil.copytree(HERE / "pi", Path(scratch) / "agent")  # Pi writes there
        prompt = (TASKS / task / "task.md").read_text().strip()
        command = ["pi", "--offline", "--no-session", "--mode", "json"]
        command += ["--agent-dir", str(INSIDE / "agent")]
        command += ["--model", f"tt-vllm/{args.model}", "--thinking", args.thinking]
        begin = time.monotonic()
        with (
            (logs / f"{task}-{run}.jsonl").open("w") as log,
            (logs / f"{task}-{run}.err").open("w") as errors,
            subprocess.Popen(  # noqa: S603 - sandboxed
                sandbox(repo, "timeout", str(args.limit), *command, "-p", prompt),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=errors,
                text=True,
            ) as pi,
        ):
            assert pi.stdout
            follow(result, pi.stdout, log)
        result.task_s = time.monotonic() - begin
        shutil.copytree(repo, logs / f"{task}-{run}", dirs_exist_ok=True)
        shutil.copy(TASKS / task / "check.py", repo / "hidden_check.py")
        check = subprocess.run(  # noqa: S603 - sandboxed
            sandbox(repo, "timeout", "60", sys.executable, "hidden_check.py"),
            capture_output=True,
            text=True,
            check=False,
        )
        result.passed = check.returncode == 0
        if not result.passed:
            lines = check.stderr.strip().splitlines() or ["no message"]
            result.note += ", " + lines[-1]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("tasks", nargs="*", help="names of tasks, all by default")
    parser.add_argument("--model", default="inkling2")
    parser.add_argument("--thinking", default="medium")
    parser.add_argument("--agents", type=int, default=1, help="how many work at once")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--limit", type=int, default=900, help="seconds per task")
    parser.add_argument(
        "--out", type=Path, default=Path(tempfile.gettempdir(), "tt-models/pi-tasks")
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = args.tasks or sorted(p.name for p in TASKS.iterdir())

    def one(job: tuple[str, int]) -> Result:
        return work(*job, args, args.out)

    jobs = [(name, run) for run in range(args.repeat) for name in names]

    print(
        "task           pass  requests  tools  prompt  output   ttft  overall  task s"
    )
    begin = time.monotonic()
    results: list[Result] = []
    with ThreadPoolExecutor(args.agents) as pool:
        for r in pool.map(one, jobs):
            results.append(r)
            prompt = r.requests[-1]["prompt"] if r.requests else 0
            overall = r.total("output") / max(r.total("total"), 1e-9)
            print(
                f"{r.task:<14} {'yes' if r.passed else 'NO':<5} {len(r.requests):>8} "
                f"{r.tool_calls:>4}/{r.tool_errors} {prompt:>7.0f} "
                f"{r.total('output'):>7.0f} {r.total('ttft'):>6.1f} {overall:>8.1f} {r.task_s:>7.1f}  "
                f"{'' if r.passed else r.note[:150]}",
                flush=True,
            )
    wall = time.monotonic() - begin
    output, total = (sum(r.total(n) for r in results) for n in ("output", "total"))
    ttft, count = (
        sum(r.total("ttft") for r in results),
        sum(len(r.requests) for r in results),
    )
    summary = {
        "passed": sum(r.passed for r in results),
        "tasks": len(results),
        "agents": args.agents,
        "thinking": args.thinking,
        "output": output,
        "overall_tok_s": output / total,
        "decode_tok_s": (output - count) / (total - ttft),
        "ttft_s": ttft / count,
        "task_s": sum(r.task_s for r in results) / len(results),
        "server_tok_s": output / wall,
    }
    print(
        json.dumps(
            {k: round(v, 2) if isinstance(v, float) else v for k, v in summary.items()}
        )
    )
    report = {**summary, "results": [asdict(r) for r in results]}
    (args.out / "summary.json").write_text(
        json.dumps(report, indent=1) + "\n", newline="\n"
    )


if __name__ == "__main__":
    main()

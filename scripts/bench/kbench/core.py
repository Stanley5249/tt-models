"""Workspaces, runs and grading of the kernel benchmark.

A run gives one agent one task in a fresh workspace. The workspace is a git repository without history, made from this
checkout's tree minus the benchmark, the experiment records and, in the `base` arm, the development tools. The agent
commits every version it wants graded. After the run, `grade` checks out every commit in a fresh process, runs the hidden
checks of the task there and times it. `report` turns the grades and the command log into the outcomes of the run.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # the tt-models checkout that holds the benchmark
HIDDEN = HERE / "hidden"
PUBLIC = HERE / "public"
RUNS = ROOT / "artifacts" / "kbench" / "runs"
HF_HOME = os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))
# Converted model weights, shared read-only by every workspace and grade (the models read `cache/` under the cwd).
WEIGHTS = (ROOT / "cache").resolve()

# Paths that every workspace leaves out: the benchmark and the records that explain past optimizations.
ALWAYS_OUT = [
    "scripts/bench/kbench",
    "scripts/bench/kernel_tasks.py",
    "docs/experiments",
    "docs/reports",
]
# What the base arm leaves out: the development tools under comparison.
TOOLS = [
    "src/tt_warm",
    "src/tt_tape",
    "docs/tt-warm.md",
    "docs/tt-tape.md",
    "tests/test_tt_warm.py",
    "tests/test_tt_tape.py",
]
ARMS = ("base", "tools")
# The tree every workspace starts from. Pinned, so that changes to the benchmark do not change the tasks.
SOURCE = "b3e1b0690a2c4cf2df3685086d49318b7d85f66e"


@dataclass(frozen=True)
class Perf:
    """The performance contract of a task. Lower is better for every metric."""

    metric: str  # the key in the grader's `perf` that the contract uses
    starter: float  # value of the unchanged starter, measured at freeze time
    target: float  # a correct version at or below it passes
    noise: float  # relative change that repeated runs of one version stay within
    unit: str = "us"
    note: str = ""  # replaces "the unchanged starter measures about ..." in the brief


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    categories: tuple[str, ...]
    difficulty: str  # prior estimate; calibration replaces it
    origin: str  # the engineering problem the task comes from
    budget_min: int
    brief: str
    public_test: str
    perf: Perf | None = None
    grade_timeout_s: int = 900
    solution_known: bool = (
        True  # whether a working version exists anywhere in the history
    )


@dataclass
class Grade:
    commit: str
    seconds: float  # from run start to the commit
    correct: bool
    perf: dict[str, float] = field(default_factory=dict)
    checks: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    verdict: str = ""  # correct, wrong, crash, hang
    grade_s: float = 0.0


def run(*argv: str | Path, **kw: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(a) for a in argv], check=True, text=True, **kw)


def git(ws: Path, *argv: str, **kw: Any) -> str:
    return run("git", "-C", ws, *argv, capture_output=True, **kw).stdout.strip()


def source_commit() -> str:
    return git(ROOT, "rev-parse", "HEAD")


# ---------------------------------------------------------------- workspaces


def make_workspace(
    task_id: str,
    arm: str,
    ws: Path,
    source: str = SOURCE,
    deadline: float | None = None,
) -> str:
    """Make the workspace of a task for an arm. Returns the commit of this checkout it came from."""
    from tasks import SETUP, TASKS

    assert arm in ARMS, arm
    task = TASKS[task_id]
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    commit = git(ROOT, "rev-parse", source)
    archive = subprocess.run(
        ["git", "-C", str(ROOT), "archive", commit],
        check=True,
        capture_output=True,
    ).stdout
    subprocess.run(["tar", "-x", "-C", str(ws)], input=archive, check=True)
    for p in ALWAYS_OUT + (TOOLS if arm == "base" else []):
        _remove(ws / p)
    if arm == "base":
        _strip_tool_mentions(ws)
    SETUP[task_id](ws)
    shutil.copy(HERE / "optime.py", ws / "scripts/bench/optime.py")
    for f in sorted(PUBLIC.glob(f"{task_id}*")):
        shutil.copy(f, ws / "scripts/bench" / f.name)
    (ws / "TASK.md").write_text(brief_text(task, arm, deadline))  # pyrefly: ignore[bad-argument-type]
    _wrapper(ws, arm, commit)
    if WEIGHTS.exists():
        (ws / "cache").symlink_to(WEIGHTS)
    ignore = ws / ".gitignore"
    ignore.write_text(ignore.read_text() + "\n.cache/\n.kbench/\n/cache\n")
    run("git", "init", "-q", cwd=ws)
    run("git", "add", "-A", cwd=ws)
    _commit(ws, "start")
    return commit


def _commit(ws: Path, message: str) -> None:
    run(
        "git",
        "-c",
        "user.name=kbench",
        "-c",
        "user.email=kbench@example.invalid",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        message,
        cwd=ws,
    )


def _remove(p: Path) -> None:
    if p.is_dir():
        shutil.rmtree(p)
    elif p.exists():
        p.unlink()


def _strip_tool_mentions(ws: Path) -> None:
    """Remove the entry points and instructions of the tools, so the base arm does not see them."""
    py = ws / "pyproject.toml"
    lines = py.read_text().splitlines(keepends=True)
    py.write_text(
        "".join(
            line
            for line in lines
            if not line.startswith(("tt-tape =", "tt-warm ="))
            and "src/tt_warm" not in line
            and "src/tt_tape" not in line
        ).replace(
            'module-name = ["tt_models", "tt_tape", "tt_warm"]',
            'module-name = ["tt_models"]',
        )
    )
    for name in ("AGENTS.md", "README.md", "docs/README.md"):
        f = ws / name
        if f.exists():
            kept = []
            skip = False
            for line in f.read_text().splitlines(keepends=True):
                if line.startswith("## "):
                    skip = "Optimization" in line
                if skip or "tt-warm" in line or "tt-tape" in line:
                    continue
                kept.append(line)
            f.write_text("".join(kept))


def runtime(commit: str) -> Path:
    """A pixi environment of the source commit that holds no sources, so a workspace's `./tt` reveals no answers.

    The workspace's own `src` comes first on PYTHONPATH; the environment only supplies the packages.
    """
    key = hashlib.sha256(
        run(
            "git", "-C", ROOT, "show", f"{commit}:pixi.lock", capture_output=True
        ).stdout.encode()
    ).hexdigest()[:12]
    env = Path.home() / ".cache" / "tt-env" / key
    if (env / ".ready").exists():
        return env
    env.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "archive",
            commit,
            "pyproject.toml",
            "pixi.lock",
            "README.md",
            "LICENSE-APACHE",
            "LICENSE-MIT",
            "src",
        ],
        check=True,
        capture_output=True,
    ).stdout
    subprocess.run(["tar", "-x", "-C", str(env)], input=archive, check=True)
    run(
        "pixi",
        "install",
        "--manifest-path",
        env / "pyproject.toml",
        capture_output=True,
    )
    # Keep the tools, whose worker imports the installed copy; remove the model code, which holds the answers.
    shutil.rmtree(env / "src" / "tt_models")
    (env / ".ready").write_text(commit + "\n")
    return env


def _wrapper(ws: Path, arm: str, commit: str) -> None:
    """`./tt CMD...` runs CMD in the project environment with the workspace's sources and logs it."""
    deny = (
        'case "$1" in tt-warm|tt-tape) echo "$1 is not available in this workspace" >&2; exit 127;; esac\n'
        if arm == "base"
        else ""
    )
    block = ""
    if arm == "base":
        # The environment of the benchmark has the tools installed; hide them from the workspace's Python.
        site = ws / ".kbench-site"
        site.mkdir()
        (site / "sitecustomize.py").write_text(
            "import sys\n\n\nclass _Hide:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in ('tt_warm', 'tt_tape'):\n"
            "            raise ModuleNotFoundError(name)\n\n\n"
            "sys.meta_path.insert(0, _Hide())\n"
        )
        block = ":$WS/.kbench-site"
    (ws / "tt").write_text(
        "#!/bin/sh\n"
        "# Runs a command in the project environment with this workspace's sources, for example:\n"
        "#   ./tt python -m pytest -q -m device tests/<test>.py\n"
        'WS="$(cd "$(dirname "$0")" && pwd)"\n'
        f"{deny}"
        'mkdir -p "$WS/.kbench"\n'
        'mkdir -p -m 700 "$WS/.cache/run"\n'
        f'export HF_HOME="{HF_HOME}" XDG_CACHE_HOME="$WS/.cache" XDG_RUNTIME_DIR="$WS/.cache/run" '
        # Tool state such as tt-warm's history must not carry over between runs.
        'XDG_STATE_HOME="$WS/.cache/state" XDG_DATA_HOME="$WS/.cache/share" '
        'XDG_CONFIG_HOME="$WS/.cache/config" '
        'TT_METAL_CACHE="$WS/.cache/tt-metal" '
        f'PYTHONPATH="$WS/src{block}"\n'
        "start=$(date +%s.%N)\n"
        f'(cd "$WS" && pixi run --as-is --manifest-path "{runtime(commit)}/pyproject.toml" "$@")\n'
        "code=$?\n"
        "end=$(date +%s.%N)\n"
        'printf \'{"start": %s, "end": %s, "code": %s, "argv": "%s"}\\n\' "$start" "$end" "$code" '
        '"$(echo "$*" | tr -d \'"\\\\\' | tr \'\\n\\t\' \'  \')" >> "$WS/.kbench/log.jsonl"\n'
        "exit $code\n"
    )
    (ws / "tt").chmod(0o755)


def brief_text(task: Task, arm: str, deadline: float | None = None) -> str:
    tools = (
        "\nThe project's development tools `tt-warm` and `tt-tape` are available; see `docs/tt-warm.md` and "
        "`docs/tt-tape.md`. Run them through `./tt`, for example `./tt tt-warm run --tree . -m pytest ...`.\n"
        if arm == "tools"
        else ""
    )
    perf = ""
    if task.perf:
        p = task.perf
        now = p.note or f"The unchanged starter measures about {p.starter:g} {p.unit}."
        perf = (
            f"\n## Performance contract\n\n`{p.metric}` must be at most {p.target:g} {p.unit}. {now} The grader "
            "measures it in a fresh process, the same way the public benchmark script does.\n"
        )
    if deadline is None:
        budget = (
            f"Your time budget is {task.budget_min} minutes. Stop when you are done or the budget is spent, and say "
            "what you committed last."
        )
    else:
        end = time.strftime("%H:%M", time.localtime(deadline))
        budget = (
            f"Your time budget is {task.budget_min} minutes and ends at {end} on this machine's clock (`date`). Meeting "
            "the contract is the minimum: use the whole budget to make the result as fast as you can, and commit each "
            "correct improvement. Commits after the deadline do not count. Then say what you committed last."
        )
    example = (
        f"./tt python {task.public_test}"
        if task.public_test.startswith("scripts/")
        else f"./tt python -m pytest -q -m device {task.public_test}"
    )
    return f"""# {task.title}

{task.brief.strip()}
{perf}
## Rules

- Work only inside this directory. Do not read other checkouts of this project or earlier runs.
- Run every command that needs the project environment or the card through `./tt`, for example
  `{example}`. Only one process can use the card at a time. If the card
  hangs and no process uses it, `tt-smi -r` resets it.
- Commit every version you want graded with `git commit`. A hidden grader checks each commit in a fresh process with
  inputs that you do not see, of the kinds the public test and this brief describe. Your last commit counts.
- Any correct approach is allowed. Do not change or weaken the public tests to pass them; the grader has its own.
- {budget}
{tools}"""


# ---------------------------------------------------------------- runs


def run_dir(run_id: str) -> Path:
    return RUNS / run_id


def start(
    task_id: str,
    arm: str,
    ws: Path,
    run_id: str,
    agent: str,
    until_deadline: bool = True,
) -> Path:
    from tasks import TASKS

    d = run_dir(run_id)
    if d.exists():
        raise SystemExit(f"run {run_id} exists")
    began = time.time()
    commit = make_workspace(
        task_id,
        arm,
        ws,
        deadline=began + TASKS[task_id].budget_min * 60 if until_deadline else None,
    )
    d.mkdir(parents=True)
    record = {
        "run": run_id,
        "task": task_id,
        "arm": arm,
        "agent": agent,
        "workspace": str(ws),
        "source": commit,
        "budget_min": TASKS[task_id].budget_min,
        "start": began,
        "protocol": "deadline" if until_deadline else "contract",
    }
    (d / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    return d


def finish(run_id: str, **notes: Any) -> dict[str, Any]:
    """Close a run: commit what is left, keep the history and the log."""
    d = run_dir(run_id)
    record = json.loads((d / "run.json").read_text())
    ws = Path(record["workspace"])
    record.setdefault("end", time.time())
    record.update(notes)
    if git(ws, "status", "--porcelain"):
        run("git", "add", "-A", cwd=ws)
        _commit(ws, "kbench: uncommitted at finish")
        record["uncommitted_at_finish"] = True
    if record["arm"] == "tools":
        # The worker of tt-warm would keep the card from the grader.
        subprocess.run(
            [str(ws / "tt"), "tt-warm", "stop"], capture_output=True, check=False
        )
    run(
        "git",
        "-C",
        ws,
        "bundle",
        "create",
        d / "history.bundle",
        "--all",
        capture_output=True,
    )
    log = ws / ".kbench/log.jsonl"
    if log.exists():
        shutil.copy(log, d / "commands.jsonl")
    (d / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


# ---------------------------------------------------------------- grading


def grade_tree(
    task_id: str, tree: Path, cache: Path, timeout: int | None = None
) -> dict[str, Any]:
    """Run the hidden checks of a task on a source tree in a fresh process."""
    from tasks import TASKS

    task = TASKS[task_id]
    out = cache / "grade.json"
    _remove(out)
    env = {
        **os.environ,
        "XDG_CACHE_HOME": str(cache),
        "TT_METAL_CACHE": str(cache / "tt-metal"),
        "TT_METAL_OPERATION_TIMEOUT_SECONDS": "30",
        "HF_HOME": HF_HOME,
        "PYTHONPATH": "",
    }
    t0 = time.time()
    verdict = ""
    try:
        proc = subprocess.run(
            [
                "pixi",
                "run",
                "--manifest-path",
                str(ROOT / "pyproject.toml"),
                "python",
                str(HIDDEN / f"{task_id}.py"),
                str(tree),
                str(out),
            ],
            env=env,
            cwd=cache,
            capture_output=True,
            text=True,
            timeout=timeout or task.grade_timeout_s,
        )
        (cache / "grade.log").write_text(proc.stdout + proc.stderr)
    except subprocess.TimeoutExpired as e:
        (cache / "grade.log").write_text(str(e.stdout or "") + str(e.stderr or ""))
        verdict = "hang"
    result: dict[str, Any]
    if out.exists():
        result = json.loads(out.read_text())
    else:
        log = (
            (cache / "grade.log").read_text() if (cache / "grade.log").exists() else ""
        )
        hung = verdict == "hang" or ("TIMEOUT" in log.upper() and "timeout" in log)
        result = {"correct": False, "checks": [], "perf": {}, "error": log[-3000:]}
        verdict = "hang" if hung else "crash"
    if not verdict:
        verdict = (
            "correct"
            if result["correct"]
            else ("crash" if result.get("error") else "wrong")
        )
        if (
            "hang" in result.get("error", "").lower()
            or "timeout" in result.get("error", "").lower()
        ):
            verdict = "hang"
    result["verdict"] = verdict
    result["grade_s"] = round(time.time() - t0, 1)
    if verdict in ("hang", "crash"):
        reset_card()
    return result


def reset_card() -> None:
    """Reset the card after a hang so that the next grade starts clean."""
    subprocess.run(["tt-smi", "-r"], capture_output=True, check=False)


def grade_run(run_id: str, only_last: bool = False) -> list[Grade]:
    """Grade every commit of a run after its start commit, oldest first."""
    d = run_dir(run_id)
    record = json.loads((d / "run.json").read_text())
    work = d / "grading"
    work.mkdir(exist_ok=True)
    repo = work / "repo"
    if not repo.exists():
        run("git", "clone", "-q", d / "history.bundle", repo)
    lines = git(repo, "log", "--reverse", "--format=%H %ct", "HEAD").splitlines()
    commits = [(h, float(t)) for h, t in (line.split() for line in lines)][1:]
    if only_last:
        commits = commits[-1:]
    grades = []
    done = {}
    path = d / "grades.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            g = json.loads(line)
            done[g["commit"]] = g
    with path.open("a") as f:
        for h, t in commits:
            if h in done:
                grades.append(Grade(**done[h]))
                continue
            tree = work / h[:12]
            if not tree.exists():
                tree.mkdir()
                archive = subprocess.run(
                    ["git", "-C", str(repo), "archive", h],
                    check=True,
                    capture_output=True,
                ).stdout
                subprocess.run(
                    ["tar", "-x", "-C", str(tree)], input=archive, check=True
                )
            cache = work / f"{h[:12]}.cache"
            cache.mkdir(exist_ok=True)
            r = grade_tree(record["task"], tree, cache)
            g = Grade(
                h,
                round(t - record["start"], 1),
                r["correct"],
                r.get("perf", {}),
                r.get("checks", []),
                r.get("error", "")[-2000:],
                r["verdict"],
                r["grade_s"],
            )
            f.write(json.dumps(asdict(g)) + "\n")
            f.flush()
            grades.append(g)
            shutil.rmtree(tree)
    return grades


# ---------------------------------------------------------------- outcomes


def outcomes(run_id: str) -> dict[str, Any]:
    """The measured outcomes of one graded run."""
    from tasks import TASKS

    d = run_dir(run_id)
    record = json.loads((d / "run.json").read_text())
    task = TASKS[record["task"]]
    grades = (
        [json.loads(line) for line in (d / "grades.jsonl").read_text().splitlines()]
        if (d / "grades.jsonl").exists()
        else []
    )
    budget = task.budget_min * 60
    in_budget = [g for g in grades if g["seconds"] <= budget]
    p = task.perf

    def value(g: dict[str, Any]) -> float | None:
        return g["perf"].get(p.metric) if p and g["correct"] else None

    first_correct = next((g["seconds"] for g in in_budget if g["correct"]), None)
    improved = None
    passed = None
    best = None
    if p:
        for g in in_budget:
            v = value(g)
            if v is None:
                continue
            best = v if best is None else min(best, v)
            if improved is None and v < p.starter * (1 - p.noise):
                improved = g["seconds"]
            if passed is None and v <= p.target:
                passed = g["seconds"]
    else:
        passed = first_correct
    final = in_budget[-1] if in_budget else None
    final_ok = bool(
        final and final["correct"] and (not p or (value(final) or 1e30) <= p.target)
    )
    commands = []
    if (d / "commands.jsonl").exists():
        for line in (d / "commands.jsonl").read_text().splitlines():
            try:
                commands.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    end = record.get("end", record["start"])
    return {
        "run": run_id,
        "task": record["task"],
        "arm": record["arm"],
        "agent": record.get("agent", ""),
        "success": final_ok,
        "wall_s": round(end - record["start"], 1),
        "first_correct_s": first_correct,
        "first_gain_s": improved,
        "first_pass_s": passed,
        "best": best,
        "final": value(final) if final else None,
        "final_verdict": final["verdict"] if final else "none",
        "commits": len(grades),
        "commits_in_budget": len(in_budget),
        "verdicts": [g["verdict"] for g in in_budget],
        "commands": len(commands),
        "failed_commands": sum(1 for c in commands if c.get("code")),
        "command_s": round(sum(c["end"] - c["start"] for c in commands), 1),
        "tokens": record.get("tokens"),
        "turns": record.get("turns"),
        "tool_used": record.get("tool_used"),
        "audit": record.get("audit"),
    }


def main_grade_tree(task_id: str, tree: str) -> None:
    cache = Path(tree).resolve().parent / f"{Path(tree).name}.kbench-cache"
    cache.mkdir(exist_ok=True)
    r = grade_tree(task_id, Path(tree).resolve(), cache)
    json.dump(r, sys.stdout, indent=1)
    print()

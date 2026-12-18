"""Kernel development benchmark on one N300d.

pixi run python scripts/bench/kbench list
pixi run python scripts/bench/kbench make TASK ARM WORKSPACE        # a workspace without a run record
pixi run python scripts/bench/kbench start TASK ARM WORKSPACE RUN   # a workspace and a timed run
pixi run python scripts/bench/kbench finish RUN [key=value ...]     # end it; notes such as tokens=12345
pixi run python scripts/bench/kbench grade RUN [--last]             # grade its commits in fresh processes
pixi run python scripts/bench/kbench grade-tree TASK TREE           # grade one source tree
pixi run python scripts/bench/kbench check TASK [--repeat N]        # grade starter, reference and broken versions
pixi run python scripts/bench/kbench report [RUN ...]               # outcomes as JSON lines
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import core
from tasks import BROKEN, REFERENCE, TASKS


def check(task_id: str, repeat: int, out: Path | None) -> None:
    """Grade the starter `repeat` times, the reference and the broken versions, each in a fresh process."""
    work = Path(tempfile.mkdtemp(prefix=f"kbench-check-{task_id}-"))
    results = []

    def grade(kind: str, ws: Path, i: int = 0) -> None:
        cache = work / f"{kind}{i}.cache"
        cache.mkdir()
        r = core.grade_tree(task_id, ws, cache)
        row = {
            "task": task_id,
            "kind": kind,
            "i": i,
            "verdict": r["verdict"],
            "perf": r.get("perf", {}),
        }
        row["failed"] = [
            c["name"] + " " + c["detail"] for c in r.get("checks", []) if not c["ok"]
        ][:5]
        row["error"] = r.get("error", "")[-400:]
        row["grade_s"] = r["grade_s"]
        print(json.dumps(row), flush=True)
        results.append(row)

    starter = work / "starter"
    core.make_workspace(task_id, "base", starter)
    for i in range(repeat):
        grade("starter", starter, i)
    if task_id in REFERENCE:
        ref = work / "reference"
        core.make_workspace(task_id, "base", ref)
        REFERENCE[task_id](ref)
        for i in range(repeat):
            grade("reference", ref, i)
    for name, plant in BROKEN.get(task_id, {}).items():
        broken = work / f"broken-{name}"
        core.make_workspace(task_id, "base", broken)
        REFERENCE[task_id](broken)
        plant(broken)
        grade(f"broken-{name}", broken)
    if out:
        with out.open("a") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
    shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("make")
    p.add_argument("task", choices=TASKS)
    p.add_argument("arm", choices=core.ARMS)
    p.add_argument("workspace", type=Path)
    p.add_argument(
        "--reference",
        action="store_true",
        help="apply the reference solution (calibration only)",
    )
    p = sub.add_parser("start")
    p.add_argument("task", choices=TASKS)
    p.add_argument("arm", choices=core.ARMS)
    p.add_argument("workspace", type=Path)
    p.add_argument("run")
    p.add_argument("--agent", default="")
    p.add_argument(
        "--contract",
        action="store_true",
        help="stop at the contract instead of the deadline (protocol 1)",
    )
    p = sub.add_parser("finish")
    p.add_argument("run")
    p.add_argument("notes", nargs="*")
    p = sub.add_parser("grade")
    p.add_argument("run")
    p.add_argument("--last", action="store_true")
    p = sub.add_parser("grade-tree")
    p.add_argument("task", choices=TASKS)
    p.add_argument("tree")
    p = sub.add_parser("check")
    p.add_argument("task", choices=TASKS)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--out", type=Path)
    p = sub.add_parser("report")
    p.add_argument("runs", nargs="*")
    a = ap.parse_args()

    if a.cmd == "list":
        for t in TASKS.values():
            print(
                f"{t.id:18} {t.difficulty:7} {t.budget_min:3} min  {', '.join(t.categories)}"
            )
    elif a.cmd == "make":
        core.make_workspace(a.task, a.arm, a.workspace.resolve())
        if a.reference:
            REFERENCE[a.task](a.workspace.resolve())
        print(a.workspace.resolve())
    elif a.cmd == "start":
        d = core.start(
            a.task, a.arm, a.workspace.resolve(), a.run, a.agent, not a.contract
        )
        print(d)
    elif a.cmd == "finish":
        notes = {}
        for n in a.notes:
            k, _, v = n.partition("=")
            try:
                notes[k] = json.loads(v)
            except json.JSONDecodeError:
                notes[k] = v
        print(json.dumps(core.finish(a.run, **notes), indent=1))
    elif a.cmd == "grade":
        for g in core.grade_run(a.run, a.last):
            print(
                json.dumps(
                    {
                        "commit": g.commit[:12],
                        "s": g.seconds,
                        "verdict": g.verdict,
                        "perf": g.perf,
                    }
                )
            )
    elif a.cmd == "grade-tree":
        core.main_grade_tree(a.task, a.tree)
    elif a.cmd == "check":
        check(a.task, a.repeat, a.out)
    elif a.cmd == "report":
        runs = a.runs or sorted(
            p.name for p in core.RUNS.iterdir() if (p / "run.json").exists()
        )
        for r in runs:
            print(json.dumps(core.outcomes(r)))


if __name__ == "__main__":
    sys.exit(main())

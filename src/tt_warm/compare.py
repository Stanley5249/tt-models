"""Time many changes of a source tree with one command.

The benchmark is any script that appends JSON lines to the file that $TT_WARM_REPORT names:

    {"name": "4 users", "ms": [31.2, 31.4, ...], "output": [...]}

`ms` has the time of every step. All variants must take the same steps on the same inputs. `output` is what the
steps computed, and a variant that changes it is reported. `name` tells several lines of one script apart.
"""

import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tt_warm import decide
from tt_warm.variants import Variant, make

type Run = Callable[[dict[str, str], Path], int]  # environment and log -> exit code


@dataclass
class Case:
    """The runs of one line of the report."""

    ms: list[list[float]] = field(default_factory=list)
    output: Any = None


@dataclass
class Tried:
    """A variant with its results."""

    name: str
    folder: Path
    diff: str
    cases: dict[str, Case] = field(default_factory=dict)
    error: str = ""


class Comparison:
    """Run the base and its variants until every verdict is clear."""

    def __init__(self, root: Path, run: Run, least: float) -> None:
        """root: the base checkout. least: the smallest change that matters, as a share of the step."""
        self.root, self.run, self.least = root, run, least
        self.folder = Path(tempfile.mkdtemp(prefix="tt-warm-"))
        self.base = self._make(Variant("base"))
        self.tried: list[Tried] = []
        self.started = time.monotonic()
        self.runs = 0

    def _make(self, variant: Variant) -> Tried:
        folder = self.folder / f"{len(list(self.folder.iterdir()))}"
        return Tried(variant.name, folder, make(variant, self.root, folder))

    def go(self, variants: list[Variant], rounds: int) -> None:
        """Run the base before and after the variants of every round."""
        self.tried = [self._make(v) for v in variants]
        # The first run compiles and loads. On Qwen4, its steps then took 1% longer too.
        self._measure(self.base)
        self.base.cases.clear()
        if not self.base.error:
            self._measure(self.base)
        if self.base.error:
            return
        for number in range(rounds):
            waiting = [t for t in self.tried if not number or self.unclear(t)]
            if not waiting:
                break
            # The other way round each time, so that a slow drift cannot favor a place in the line.
            for tried in waiting[:: -1 if number % 2 else 1]:
                self._measure(tried)
            self._measure(self.base)

    def _measure(self, tried: Tried) -> None:
        report, log = tried.folder / "report", tried.folder / "log"
        report.unlink(missing_ok=True)
        path = f"{tried.folder / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
        code = self.run({"PYTHONPATH": path, "TT_WARM_REPORT": str(report)}, log)
        self.runs += 1
        if code or not report.exists():
            tried.error = f"exit code {code}: {_reason(log)}"
            return
        lines = [json.loads(line) for line in report.read_text().splitlines()]
        steps = {found.get("name", ""): len(found["ms"]) for found in lines}
        wanted = {name: len(case.ms[0]) for name, case in self.base.cases.items()}
        if len(steps) < len(lines) or (wanted and steps != wanted):
            tried.error = f"reported the steps {steps} and not {wanted} as the base"
            return
        for found in lines:
            case = tried.cases.setdefault(found.get("name", ""), Case())
            if case.ms and case.output != found.get("output"):
                tried.error = "two runs of this version gave different outputs"
            case.ms.append(found["ms"])
            case.output = found.get("output")

    # -- results -----------------------------------------------------------------------

    def changes(self, tried: Tried) -> dict[str, decide.Change]:
        """The change of every case, against the base runs around the variant's own runs."""
        return {
            name: decide.change(base.ms[: len(runs) + 1], runs)
            for name, base in self.base.cases.items()
            for runs in [tried.cases[name].ms]
        }

    def usual(self, name: str) -> float:
        """The base's time of a step."""
        runs = self.base.cases[name].ms
        return sum(map(sum, runs)) / sum(map(len, runs))

    def unclear(self, tried: Tried) -> bool:
        """Whether another round could settle it."""
        return not tried.error and any(
            change.verdict(self.least * self.usual(name)) == "unclear"
            for name, change in self.changes(tried).items()
        )

    def rows(self) -> list[dict[str, Any]]:
        """One row per variant and case."""
        out: list[dict[str, Any]] = []
        for name, case in self.base.cases.items():
            row = {"variant": "base", "case": name, "ms": round(self.usual(name), 3)}
            out.append(row | {"runs": len(case.ms), "note": self.base.error})
        for tried in self.tried:
            notes: list[str] = [] if tried.diff else ["no difference from the base"]
            if tried.error:
                out.append(
                    {"variant": tried.name, "verdict": "failed", "note": tried.error}
                )
                continue
            for name, change in self.changes(tried).items():
                same = tried.cases[name].output == self.base.cases[name].output
                row = {
                    "variant": tried.name,
                    "case": name,
                    "ms": round(self.usual(name) + change.ms, 3),
                    "change_ms": round(change.ms, 3),
                    "margin_ms": round(change.margin, 3),
                    "verdict": change.verdict(self.least * self.usual(name)),
                    "runs": len(tried.cases[name].ms),
                }
                out.append(
                    row
                    | {"note": "; ".join(notes + ([] if same else ["OUTPUT DIFFERS"]))}
                )
        return out

    def close(self) -> None:
        """Delete the copies."""
        shutil.rmtree(self.folder)


def _reason(log: Path) -> str:
    """The line of a log that says why a run failed."""
    lines = [
        x.strip() for x in log.read_text(errors="replace").splitlines() if x.strip()
    ]
    for i, line in enumerate(lines):
        if "error:" in line:  # of the compiler
            return line[:300]
        if line == "info:" and lines[i + 1 :]:  # of TT_FATAL
            return lines[i + 1][:300]
    found = [x for x in lines if "Error" in x or x.startswith("tt-warm:")]
    return (found or lines or ["no output"])[-1][:300]

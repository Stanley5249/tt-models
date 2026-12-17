"""Time many changes of a source tree with one command.

The benchmark is any script that appends JSON lines to the file that $TT_WARM_REPORT names:

    {"name": "4 users", "ms": [31.2, 31.4, ...], "output": [...]}

`ms` has the time of every step. All variants must take the same steps on the same inputs. `output` is what the
steps computed, and a variant that changes it is reported. `name` tells several lines of one script apart.
"""

import json
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tt_warm import decide
from tt_warm.client import LATE
from tt_warm.variants import Variant, make

# environment, log and time limit in seconds -> exit code
type Run = Callable[[dict[str, str], Path, float], int]


# A variant that takes much longer than the base hangs. It may compile every kernel and load the weights again.
FIRST_LIMIT, SPARE, FACTOR = 600.0, 45.0, 3.0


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

    def __init__(
        self, root: Path, run: Run, least: decide.Least, limit: float | None = None
    ) -> None:
        """root: the base checkout. least: the smallest change that matters.

        limit: seconds that a run may take. Without it, the base's run decides.
        """
        self.root, self.run, self.least = root, run, least
        self.folder = Path(tempfile.mkdtemp(prefix="tt-warm-"))
        self.base = self._make(Variant("base"))
        self.tried: list[Tried] = []
        self.started = time.monotonic()
        self.runs = 0
        self.fixed, self.limit = limit, limit or FIRST_LIMIT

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
            began = time.monotonic()
            self._measure(self.base)
            self.limit = self.fixed or SPARE + FACTOR * (time.monotonic() - began)
        for number in range(rounds):
            # A failed base run leaves the variants nothing to compare with, so stop.
            waiting = [t for t in self.tried if not number or self.unclear(t)]
            if self._failed() or not waiting:
                break
            # The other way round each time, so that a slow drift cannot favor a place in the line.
            for tried in waiting[:: -1 if number % 2 else 1]:
                self._measure(tried)
            self._measure(self.base)

    def _failed(self) -> bool:
        return bool(self.base.error)

    def _measure(self, tried: Tried) -> None:
        """Run one version and say at once what came out."""
        self._read(tried)
        times = ", ".join(
            f"{name} {sum(case.ms[-1]) / len(case.ms[-1]):.3f} ms".strip()
            for name, case in tried.cases.items()
        )
        if any(c.output != self.base.cases[n].output for n, c in tried.cases.items()):
            times += ", OUTPUT DIFFERS"
        seconds = time.monotonic() - self.started
        print(
            f"{seconds:4.0f} s  {tried.name}: {'; '.join(filter(None, [times, tried.error]))}",
            file=sys.stderr,
            flush=True,
        )

    def _read(self, tried: Tried) -> None:
        report, log = tried.folder / "report", tried.folder / "log"
        report.unlink(missing_ok=True)
        path = f"{tried.folder / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
        code = self.run(
            {"PYTHONPATH": path, "TT_WARM_REPORT": str(report)}, log, self.limit
        )
        self.runs += 1
        if code == LATE:
            tried.error = f"no end after {self.limit:.0f} s, so it may hang"
        elif code or not report.exists():
            tried.error = f"exit code {code}: {_reason(log)}"
        text = report.read_text() if report.exists() else ""
        try:
            lines = [json.loads(line) for line in text.splitlines()]
        except json.JSONDecodeError:  # the run ended while it wrote
            tried.error = tried.error or "the report has a broken line"
            return
        steps = {found.get("name", ""): len(found["ms"]) for found in lines}
        wanted = {name: len(case.ms[0]) for name, case in self.base.cases.items()}
        if tried.error:  # the cases before the failure still count
            wanted = {name: n for name, n in wanted.items() if name in steps}
        if len(steps) < len(lines) or (self.base.cases and steps != wanted):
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
            if name in tried.cases
            for runs in [tried.cases[name].ms]
        }

    def usual(self, name: str) -> float:
        """The base's time of a step."""
        runs = self.base.cases[name].ms
        return sum(map(sum, runs)) / sum(map(len, runs))

    def unclear(self, tried: Tried) -> bool:
        """Whether another round could settle it."""
        return not tried.error and any(
            change.verdict(self.least.ms(self.usual(name))) == "unclear"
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
            for name, change in self.changes(tried).items():
                same = tried.cases[name].output == self.base.cases[name].output
                row = {
                    "variant": tried.name,
                    "case": name,
                    "ms": round(self.usual(name) + change.ms, 3),
                    "change_ms": round(change.ms, 3),
                    "margin_ms": round(change.margin, 3),
                    "verdict": change.verdict(self.least.ms(self.usual(name))),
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
        if "| critical |" in line:  # of TTNN, before a hang can hide the exception
            return line.split("|")[-1].strip()[:300]
        if line == "info:" and lines[i + 1 :]:  # of TT_FATAL
            return lines[i + 1][:300]
    found = [
        x for x in lines if "Error" in x or x.startswith(("tt-warm:", "Timeout ("))
    ]
    return (found or lines or ["no output"])[-1][:300]

"""Compare the tensors of two runs, and find the op where they part.

An op is the root of a divergence when what it wrote differs beyond the tolerance and what it read does not. Ops
after a root usually differ because their inputs do.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from tt_tape.bits import bits

if TYPE_CHECKING:
    from tt_tape.tap import Event
    from tt_tape.tape import Tape


@dataclass
class Diff:
    """How one tensor of an op differs from the reference, over all chips."""

    role: str
    exact: bool
    changed: int = 0  # elements
    size: int = 0
    max_abs: float = 0.0
    rel: float = 0.0  # |a - b| / |a| in the L2 norm, or the share of changed integers
    shape: bool = True  # whether the shapes match
    where: list[int] | None = None  # chip and index of the first changed element
    note: str = ""

    def text(self) -> str:
        """One short line."""
        if self.note:
            return f"{self.role}: {self.note}"
        if not self.shape:
            return f"{self.role}: other shape"
        if self.exact:
            return f"{self.role}: equal"
        return f"{self.role}: {self.changed}/{self.size} differ, rel {self.rel:.2e}, max {self.max_abs:.3g} at {self.where}"


def measure(
    role: str, reference: list[torch.Tensor], value: list[torch.Tensor]
) -> Diff:
    """Compare the chips of a tensor with those of the reference."""
    if len(reference) != len(value) or any(
        a.shape != b.shape for a, b in zip(reference, value, strict=True)
    ):
        return Diff(role, exact=False, shape=False, rel=math.inf)
    diff = Diff(role, exact=True)
    squares = norm = 0.0
    for chip, (a, b) in enumerate(zip(reference, value, strict=True)):
        diff.size += a.numel()
        if a.dtype == b.dtype and torch.equal(bits(a), bits(b)):
            continue
        floating = a.is_floating_point() or b.is_floating_point()
        x, y = a.double(), b.double()
        both_nan = (
            x.isnan() & y.isnan() if floating else torch.zeros_like(x, dtype=torch.bool)
        )
        changed = (x != y) & ~both_nan
        n = int(changed.sum())
        if n == 0:
            continue
        diff.exact = False
        diff.changed += n
        if diff.where is None:
            diff.where = [chip, *torch.nonzero(changed)[0].tolist()]
        delta = (x - y).abs().nan_to_num(nan=math.inf)
        diff.max_abs = max(diff.max_abs, float(delta.max()))
        if floating:
            squares += float((delta[changed] ** 2).sum())
            norm += float((x.nan_to_num() ** 2).sum())
        else:
            squares += n
            norm += a.numel()
    if not diff.exact:
        diff.rel = math.sqrt(squares / norm) if norm else math.inf
    return diff


@dataclass
class Check:
    """When an op counts as diverged. tol: the largest relative error that is still the same."""

    tol: float = 1e-6
    stop: bool = True  # end the run at the first divergence

    def bad(self, diff: Diff) -> bool:
        """Whether one tensor diverged."""
        return not diff.exact and not diff.rel <= self.tol  # NaN is bad too

    def diverges(self, event: Event) -> bool:
        """Whether an op is a root: it wrote something wrong from inputs that were right."""
        written = [d for d in event.diff if not d.role.startswith("in")]
        # A different weight is a cause, not an effect of an earlier op.
        read = [d for d in event.diff if d.role.startswith("in") and not d.note]
        return any(self.bad(d) for d in written) and not any(self.bad(d) for d in read)


@dataclass
class Finding:
    """Where two tapes part."""

    first_change: Event | None  # the first op that wrote something different at all
    root: Event | None  # the first op whose output diverged from equal inputs
    missing: list[str]  # ops of the reference that the run lacks, before the root
    extra: list[str]  # ops of the run that the reference lacks, before the root
    compared: int  # ops compared until the root


def localize(reference: Tape, run: Tape, check: Check) -> Finding:
    """Align the ops of two tapes by where the code called them, and find the first that diverged."""
    a = [e.key for e in reference.events]
    b = [e.key for e in run.events]
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    missing: list[str] = []
    extra: list[str] = []
    first_change: Event | None = None
    compared = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            missing += a[i1:i2]
            extra += b[j1:j2]
            continue
        for i, j in zip(range(i1, i2), range(j1, j2), strict=True):
            mine, theirs = run.events[j], reference.events[i]
            mine.diff = diffs(theirs, mine)
            compared += 1
            written = [d for d in mine.diff if not d.role.startswith("in")]
            if first_change is None and any(not d.exact for d in written):
                first_change = mine
            if check.diverges(mine):
                return Finding(first_change, mine, missing, extra, compared)
    return Finding(first_change, None, missing, extra, compared)


def diffs(reference: Event, event: Event) -> list[Diff]:
    """Compare every tensor of an op with the same role in the reference."""
    out = []
    for mine in (*event.inputs, *event.outputs):
        theirs = reference.tensor(mine.role)
        if theirs is None:
            continue
        if mine.weight != theirs.weight:
            note = f"weight {Path(mine.weight).name or 'computed'} in place of {Path(theirs.weight).name or 'computed'}"
            out.append(Diff(mine.role, exact=False, rel=math.inf, note=note))
            continue
        if mine.value is None or theirs.value is None:
            continue
        out.append(measure(mine.role, theirs.value, mine.value))
    return out


def report(finding: Finding, run: Tape) -> dict[str, Any]:
    """A summary for people and agents."""
    out: dict[str, Any] = {"compared": finding.compared}
    for name in ("first_change", "root"):
        event = getattr(finding, name)
        out[name] = None if event is None else describe(event)
    if finding.missing or finding.extra:
        out["missing"] = finding.missing[:10]
        out["extra"] = finding.extra[:10]
    out["events"] = len(run.events)
    return out


def describe(event: Event) -> dict[str, Any]:
    """An op with its differences."""
    return {
        "index": event.index,
        "op": event.op,
        "scope": event.scope,
        "stack": event.stack[:4],
        "diff": [d.text() for d in event.diff if not d.exact],
    }

"""Say where the cores of a hung program wait, while they still wait.

tt-metal raises when a wait for the device sees no progress for the operation timeout. Before it raises, it runs the
command in `TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE`, which the worker sets to this module. Here tt-triage, which
the ttnn wheel ships, reads the call stack of every core and the state of every circular buffer. The report groups the
cores that wait at the same line, and prints that line from the source that the run used.

The raw output of tt-triage stays in the folder of the report, for questions that the summary does not answer.
"""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# Seconds without progress after which a program counts as hung. A run sets its own with TT_WARM_HANG.
SECONDS = 10.0
SCRIPTS = (
    "dump_callstacks",
    "dump_circular_buffers",
    "dump_semaphores",
    "dump_running_operations",
)
REPORT = "report.json"
FRAME = re.compile(r"#\d+ (?:0x[0-9A-Fa-f]+ in )?(\S+) \(\) at (\S+) (\d+):\d+")


def command(folder: Path) -> str:
    """The value of TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE. tt-metal runs it with `system`."""
    # -I: the PYTHONPATH of a run may hold an older copy of tt_warm.
    return f"{sys.executable} -I -m tt_warm.hang {folder}"


STORE = "tt-warm/kernels/"


def origins(folder: Path) -> dict[str, tuple[str, str]]:
    """The copy and the source of each kernel that `tt_warm.kernels.freeze` copied, by `_key`."""
    found: dict[str, tuple[str, str]] = {}
    file = folder / "kernels.jsonl"
    if file.exists():
        for line in file.read_text().splitlines():
            copy, source = json.loads(line)
            found[_key(copy)] = (copy, source)
    return found


def _key(path: str) -> str:
    """The part of a copy's path that names it. Debug info may hold it relative to the folder of the build."""
    return path.rpartition(STORE)[2] if STORE in path else path


@dataclass
class Wait:
    """Cores that run one kernel on one RISC-V and stand at the same line of it."""

    kernel: str
    risc: str
    where: str  # file:line in the source, or what the core does when no kernel line is known
    line: str  # the text of that line
    cores: list[str] = field(default_factory=list)


def _sections(text: str) -> dict[str, list[dict[str, str]]]:
    """The tables of `triage.py --llm-output`: a line `name.py:`, maybe notes, then CSV."""
    out: dict[str, list[dict[str, str]]] = {}
    name, lines = "", list[str]()
    for line in [*text.splitlines(), "end.py:"]:
        if re.fullmatch(r"\w+\.py:", line):
            if name:
                table = [line for line in lines if not line.startswith("  ")]
                out[name] = list(csv.DictReader(io.StringIO("\n".join(table))))
            name, lines = line[:-4], list[str]()
        elif line.strip():
            lines.append(line)
    return out


def waits(
    rows: list[dict[str, str]], sources: dict[str, tuple[str, str]]
) -> list[Wait]:
    """Group the cores by kernel, RISC-V and the innermost line of the kernel's own source."""
    groups: dict[tuple[str, str, str], Wait] = {}
    for row in rows:
        kernel, risc = row.get("Kernel Name", ""), row.get("RiscV", "")
        if not kernel or kernel == "N/A" or risc == "erisc":
            continue
        frames = FRAME.findall(row.get("Kernel Callstack", "").replace("\\n", "\n"))
        where, text = _place(frames, sources)
        key = (kernel, risc, where)
        if key not in groups:
            groups[key] = Wait(kernel, risc, where, text)
        groups[key].cores.append(f"{row.get('Dev', '?')}:{row.get('Loc', '?')}")
    return sorted(groups.values(), key=lambda w: (w.kernel, w.risc))


def _place(
    frames: list[tuple[str, str, str]], sources: dict[str, tuple[str, str]]
) -> tuple[str, str]:
    """The first frame in a kernel's own file and the call that it waits in, else the innermost function."""
    for i, (_function, file, line) in enumerate(frames):
        if STORE not in file:
            continue  # a header of tt-metal
        copy, source = sources.get(_key(file), (file, file))
        text = _line(Path(copy), int(line))
        # The frames under a kernel's line are TT-Metal's; the outermost of them is the API that the kernel called.
        call = f" in {frames[i - 1][0].removeprefix('ckernel::')}" if i else ""
        return f"{source}:{line}{call}", text
    if frames:
        return f"outside a kernel, in {frames[0][0]}: finished, or not started", ""
    return "no call stack", ""


def _line(path: Path, number: int) -> str:
    try:
        return path.read_text().splitlines()[number - 1].strip()
    except (OSError, IndexError):
        return ""


def buffers(rows: list[dict[str, str]]) -> list[tuple[str, list[str]]]:
    """Circular buffers that hold pages, as one line per pattern with the cores that share it."""
    by_core: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        size, held = row.get("Size (pages)", "0"), row.get("Occupancy", "0")
        pushed = row.get("Pushed", "0")
        if pushed in ("", "0") and held in ("", "0"):
            continue
        core = f"{row.get('Dev', '?')}:{row.get('Loc', '?')}"
        by_core[core].append(
            f"CB {row.get('CB', '?')} holds {held} of {size} pages ({pushed} pushed, {row.get('Popped', '?')} popped)"
        )
    patterns: dict[str, list[str]] = defaultdict(list)
    for core, state in by_core.items():
        patterns["; ".join(state)].append(core)
    return sorted(patterns.items(), key=lambda p: -len(p[1]))


def _core(row: dict[str, str]) -> str:
    return f"{row.get('Dev', '?')}:{row.get('Loc', '?')}"


def semaphores(rows: list[dict[str, str]]) -> list[tuple[str, list[str]]]:
    """The values of semaphores, as one line per pattern with the cores that share it.

    A program semaphore is shown by its id, a global one, which tt-triage lists only when it changed, by address.
    """
    by_core: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        kind = row.get("Kind", "")
        name = (
            f"semaphore {row.get('Id', '?')}"
            if kind == "program"
            else f"global semaphore {row.get('Address', '?')}"
        )
        start = row.get("Initial", "")
        known = f" (set to {start})" if start not in ("", "N/A", "None") else ""
        by_core[f"{row.get('Dev', '?')}:{row.get('Loc', '?')}"].append(
            f"{name} is {row.get('Value', '?')}{known}"
        )
    patterns: dict[str, list[str]] = defaultdict(list)
    for core, state in by_core.items():
        patterns["; ".join(state)].append(core)
    return sorted(patterns.items(), key=lambda p: -len(p[1]))


def summary(
    wait_list: list[Wait],
    buffer_list: list[tuple[str, list[str]]],
    ops: list[dict[str, str]],
    semaphore_list: list[tuple[str, list[str]]],
) -> str:
    out = [
        f"running: op {op.get('Op Id', '?')} {op.get('Op Name', '?')} on {op.get('Core Cnt', '?')} cores"
        for op in ops[:1]
    ]
    out.append("where the cores wait:")
    for w in wait_list:
        out.append(f"  {w.kernel} {w.risc}, {_count(w.cores)}: {w.where}")
        if w.line:
            out.append(f"      {w.line}")
    if buffer_list:
        out.append("circular buffers that hold pages:")
        out += [f"  {_count(cores)}: {state}" for state, cores in buffer_list[:6]]
    if semaphore_list:
        out.append("semaphores:")
        out += [f"  {_count(cores)}: {state}" for state, cores in semaphore_list[:6]]
    return "\n".join(out)


def _count(cores: list[str]) -> str:
    return (
        f"{len(cores)} core"
        + ("s" if len(cores) > 1 else "")
        + (f" ({cores[0]})" if len(cores) == 1 else "")
    )


def triage(folder: Path) -> dict[str, list[dict[str, str]]]:
    """Run tt-triage on the hung devices of this process and keep its output."""
    import triage as package

    script = Path(package.__file__).parent / "triage.py"
    done = subprocess.run(  # noqa: S603
        [sys.executable, str(script), *[f"--run={s}" for s in SCRIPTS], "--llm-output"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    (folder / "triage.csv").write_text(done.stdout, newline="\n")
    (folder / "triage.err").write_text(done.stderr, newline="\n")
    return _sections(done.stdout)


def main() -> None:
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    tables: dict[str, list[dict[str, str]]] = {}
    try:
        tables = triage(folder)
    except Exception as error:  # noqa: BLE001, the report says what failed
        sys.stderr.write(f"tt-warm: tt-triage failed: {error}\n")
    wait_list = waits(tables.get("dump_callstacks", []), origins(folder.parent))
    # Only the cores of the hung program: dispatch and Ethernet cores keep semaphores of their own.
    ours = {core for w in wait_list for core in w.cores}
    buffer_list = buffers(tables.get("dump_circular_buffers", []))
    text = summary(
        wait_list,
        buffer_list,
        tables.get("dump_running_operations", []),
        semaphores([r for r in tables.get("dump_semaphores", []) if _core(r) in ours]),
    )
    seconds = round(time.perf_counter() - begin, 2)
    report = {
        "seconds": seconds,
        "waits": [w.__dict__ for w in wait_list],
        "buffers": [{"state": s, "cores": c} for s, c in buffer_list],
        "summary": text,
    }
    (folder / REPORT).write_text(json.dumps(report, indent=1), newline="\n")
    # The command's own output may be captured, as pytest does, so the client prints the summary.
    sys.stderr.write(f"tt-warm: a program made no progress, see {folder / REPORT}\n")
    sys.stderr.flush()


if __name__ == "__main__":
    main()

"""Record a run op by op, and find where two runs part.

tt-warm run -m tt_tape record base.tape -- scripts/bench/steps.py inkling2 --eager --steps 2
tt-warm run --tree try1 -m tt_tape record try1.tape --ref base.tape -- scripts/bench/steps.py inkling2 --eager --steps 2
tt-tape diff base.tape try1.tape
tt-tape show base.tape --grep matmul
"""

from __future__ import annotations

import argparse
import contextlib
import json
import runpy
import sys
import time
from pathlib import Path
from typing import Any

from tt_tape import Diverged
from tt_tape.compare import Check, describe, localize, report
from tt_tape.hook import Window


def record(args: argparse.Namespace) -> int:
    """Run a script under the recorder."""
    from tt_tape.tap import Recorder
    from tt_tape.tape import Tape, Writer

    reference = Tape(args.ref) if args.ref else None
    check = Check(args.tol, stop=not args.no_stop)
    meta = {
        "argv": args.command,
        "ref": str(args.ref or ""),
        "tol": args.tol,
        "window": args.window,
        "calls": args.calls,
    }
    writer = Writer(args.tape, meta)
    started = time.perf_counter()
    code = 0
    window = Window(args.window, _numbers(args.calls)) if args.window else None
    recorder = Recorder(
        writer,
        reference,
        check,
        limit=int(args.limit_mb * (1 << 20)),
        active=window,
        lockstep=args.lockstep,
    )
    with contextlib.ExitStack() as stack:
        if window is not None:
            stack.enter_context(window)
        stack.enter_context(recorder)
        try:
            _run(args.command)
        except Diverged:
            code = 3
        except SystemExit as end:
            code = end.code if isinstance(end.code, int) else int(end.code is not None)
    seconds = time.perf_counter() - started
    out: dict[str, Any] = {
        "tape": str(args.tape),
        "events": recorder.index,
        "seconds": round(seconds, 2),
        "reading_seconds": round(recorder.reading, 2),
    }
    if reference is not None:
        out["root"] = describe(recorder.first) if recorder.first else None
    if recorder.lockstep:
        out["diverged"] = len(recorder.diverged)
        out["forced"] = sum(len(e.forced) for e in recorder.diverged)
        out["sites"] = sorted(
            {f"{e.op} @ {e.stack[0] if e.stack else '?'}" for e in recorder.diverged}
        )[:20]
    print("tt-tape: " + json.dumps(out), file=sys.stderr)
    return code


def _numbers(text: str | None) -> set[int] | None:
    """'5,7-9' as {5, 7, 8, 9}."""
    if not text:
        return None
    out: set[int] = set()
    for part in text.split(","):
        first, _, last = part.partition("-")
        out |= set(range(int(first), int(last or first) + 1))
    return out


def _run(command: list[str]) -> None:
    sys.argv = list(command)
    if command[0] == "-m":
        sys.argv = command[1:]
        runpy.run_module(command[1], run_name="__main__", alter_sys=True)
    else:
        sys.path.insert(0, str(Path(command[0]).resolve().parent))
        runpy.run_path(command[0], run_name="__main__")


def capture(args: argparse.Namespace) -> int:
    """Run a script and save chosen calls of a function."""
    from tt_tape.replay import Capture

    code = 0
    with Capture(args.target, args.folder, _numbers(args.calls) or {0}) as saving:
        try:
            _run(args.command)
        except SystemExit as end:
            code = end.code if isinstance(end.code, int) else int(end.code is not None)
    out: dict[str, Any] = {
        "saved": [str(f) for f in saving.saved],
        "eager_ms": round(saving.seconds * 1e3, 3),
    }
    if saving.error:
        out["error"] = saving.error
    print("tt-tape: " + json.dumps(out), file=sys.stderr)
    return code or int(not saving.saved)


def replay(args: argparse.Namespace) -> int:
    """Run the current version of a function on saved calls."""
    from tt_tape import replay as replaying

    code = 0
    try:
        for call in args.calls:
            result = replaying.replay(call, args.target, args.runs)
            out = {
                "call": str(call),
                "trace_ms": round(result.trace_ms, 4),
                "spread_ms": round(result.spread_ms, 4),
                "eager_ms": round(result.eager_ms, 3),
                "setup_s": round(result.setup_s, 2),
                "equal": all(d.exact for d in (*result.outputs, *result.written)),
                "diff": [
                    d.text() for d in (*result.outputs, *result.written) if not d.exact
                ][:5],
                "frozen": result.frozen,
                "explained": result.explained,
            }
            print(
                json.dumps(out) if args.json else f"{call}: {result.text()}", flush=True
            )
            code = code or (0 if out["equal"] else 4)
    finally:
        replaying.close()
    return code


def diff(args: argparse.Namespace) -> int:
    """Compare two tapes offline."""
    from tt_tape.tape import Tape

    reference, run = Tape(args.reference), Tape(args.run)
    finding = localize(reference, run, Check(args.tol))
    print(json.dumps(report(finding, run), indent=1))
    return 0 if finding.root is None else 3


def show(args: argparse.Namespace) -> int:
    """List the ops of a tape."""
    from tt_tape.tape import Tape

    tape = Tape(args.tape)
    for event in tape.events:
        if args.grep and not all(w in event.key for w in args.grep):
            continue
        shapes = " ".join(f"{t.role}{t.shape}" for t in event.outputs)
        print(
            f"{event.index:6d} {event.op:32s} {event.scope:24s} {event.stack[0] if event.stack else ''}  {shapes}"
        )
    return 0


def _command_start(argv: list[str], record: argparse.ArgumentParser) -> int:
    """Where the command of `record` starts. Some launchers drop the `--` before it, such as `tt-warm run -m`."""
    if argv[:1] not in (["record"], ["capture"]):
        return len(argv)
    takes = {s: a.nargs != 0 for a in record._actions for s in a.option_strings}  # noqa: SLF001
    at, positional = 1, 0
    while at < len(argv):
        word = argv[at]
        if word == "--":
            return at
        if word in takes:
            at += 1 + takes[word]
        elif positional == 0 and not word.startswith("-"):
            positional, at = 1, at + 1
        else:
            return at
    return at


def main() -> None:
    """Parse arguments and run a subcommand."""
    parser = argparse.ArgumentParser(prog="tt-tape", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="do", required=True)
    one = sub.add_parser("record", help="run a script and record its ops")
    one.add_argument("tape", type=Path)
    one.add_argument("--ref", type=Path, help="a tape to compare with while running")
    one.add_argument(
        "--tol",
        type=float,
        default=1e-6,
        help="largest relative L2 error that counts as equal",
    )
    one.add_argument(
        "--no-stop", action="store_true", help="run to the end after a divergence"
    )
    one.add_argument(
        "--lockstep",
        action="store_true",
        help="give every op the inputs that it had in the reference, so each op is judged on its own",
    )
    one.add_argument(
        "--limit-mb", type=float, default=64, help="keep no values of larger tensors"
    )
    one.add_argument(
        "--window", help="record only inside this function, package.module:Class.method"
    )
    one.add_argument(
        "--calls",
        help="record only these calls of the window, such as 5 or 5-7, from 0",
    )
    two = sub.add_parser("diff", help="find the first op where two tapes part")
    two.add_argument("reference", type=Path)
    two.add_argument("run", type=Path)
    two.add_argument("--tol", type=float, default=1e-6)
    four = sub.add_parser(
        "capture", help="run a script and save calls of a function with their inputs"
    )
    four.add_argument("folder", type=Path)
    four.add_argument("--target", required=True, help="package.module:Class.method")
    four.add_argument(
        "--calls", default="0", help="which calls to save, such as 5 or 5-7, from 0"
    )
    five = sub.add_parser(
        "replay",
        help="run the function of this tree on a saved call, check and time it",
    )
    five.add_argument("calls", type=Path, nargs="+")
    five.add_argument("--target", help="another function with the same arguments")
    five.add_argument("--runs", type=int, default=200, help="trace replays per batch")
    five.add_argument("--json", action="store_true")
    three = sub.add_parser("show", help="list the ops of a tape")
    three.add_argument("tape", type=Path)
    three.add_argument("--grep", nargs="*")
    argv = sys.argv[1:]
    cut = _command_start(argv, one if argv[:1] == ["record"] else four)
    args = parser.parse_args(argv[:cut])
    args.command = argv[cut + (argv[cut : cut + 1] == ["--"]) :]
    if args.do in ("record", "capture") and not args.command:
        parser.error(f"{args.do} needs a command after --")
    commands = {
        "record": record,
        "capture": capture,
        "replay": replay,
        "diff": diff,
        "show": show,
    }
    sys.exit(commands[args.do](args))


if __name__ == "__main__":
    main()

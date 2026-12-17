"""Run Python commands on a card that stays open: `tt-warm run bench.py --steps 200`."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from tt_warm import client
from tt_warm.compare import Comparison
from tt_warm.compare import __doc__ as compare_help
from tt_warm.decide import Least
from tt_warm.variants import EditError, Variant, grid


def compare(args: argparse.Namespace, argv: list[str]) -> int:
    """Time variants and print a table."""
    variants = [Variant(name, tuple(edits)) for name, *edits in args.tries]
    try:
        variants += [v for edit, *values in args.grid for v in grid(edit, values)]
    except EditError as error:
        sys.exit(f"tt-warm: {error}")
    folder = os.open(os.devnull, os.O_RDONLY)

    def one(env: dict[str, str], log: Path, limit: float) -> int:
        with log.open("wb") as file:
            return client.run(argv, limit, env, (folder, file.fileno(), file.fileno()))

    comparison = Comparison(args.tree.resolve(), one, args.least, args.timeout)
    try:
        comparison.go(variants, args.rounds)
    except EditError as error:
        sys.exit(f"tt-warm: {error}")
    rows = comparison.rows()
    seconds = time.monotonic() - comparison.started
    record(comparison, rows, argv, args.note, seconds)
    if args.json:
        print(json.dumps(rows))
    else:
        table(rows)
        print(
            f"{comparison.runs} runs in {seconds:.0f} s. A change below {args.least.text} counts as same."
        )
    if comparison.base.error:
        print(f"tt-warm: the base failed, {comparison.base.error}", file=sys.stderr)
        return 1
    if any("verdict" in row and row["verdict"] == "failed" for row in rows):
        print(f"tt-warm: logs are in {comparison.folder}", file=sys.stderr)
        return 1
    comparison.close()
    return 0


def table(rows: list[dict[str, Any]]) -> None:
    """Print rows with the columns that any of them has."""
    names = list(dict.fromkeys(name for row in rows for name in row if name != "note"))
    names.append("note")  # the longest comes last
    names = [n for n in names if any(row.get(n) not in {None, ""} for row in rows)]
    cells = [names, *([str(row.get(n, "")) for n in names] for row in rows)]
    widths = [max(map(len, column)) for column in zip(*cells, strict=True)]
    for line in cells:
        print("  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)).rstrip())


def history_file() -> Path:
    """All comparisons on this machine, from every checkout."""
    state = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(state) / "tt-warm" / "history.jsonl"


def record(
    comparison: Comparison,
    rows: list[dict[str, Any]],
    argv: list[str],
    note: str,
    seconds: float,
) -> None:
    """Keep what was tried, so that nobody has to try it again."""
    git = [
        "git",
        "-C",
        str(comparison.root),
        "describe",
        "--always",
        "--dirty",
        "--abbrev=12",
    ]
    revision = subprocess.run(git, capture_output=True, text=True, check=False)  # noqa: S603
    entry = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tree": str(comparison.root),
        "revision": revision.stdout.strip(),
        "command": argv,
        "note": note,
        "seconds": round(seconds),
        "rows": rows,
        "diffs": {t.name: t.diff for t in comparison.tried},
    }
    history_file().parent.mkdir(parents=True, exist_ok=True)
    with history_file().open("a", newline="\n") as file:
        file.write(json.dumps(entry) + "\n")


def history(words: list[str], *, diffs: bool) -> None:
    """Print the comparisons that contain all words."""
    lines = history_file().read_text().splitlines() if history_file().exists() else []
    for line in lines:
        if not all(word.lower() in line.lower() for word in words):
            continue
        entry = json.loads(line)
        print(
            f"{entry['time']} {entry['revision']} {' '.join(entry['command'])}  {entry['note']}"
        )
        table(entry["rows"])
        if diffs:
            print("\n".join(entry["diffs"].values()))
        print()


def _least(text: str) -> Least:
    least = Least(text)
    least.ms(1)  # raises ValueError for anything but a number and a unit
    return least


def main() -> int:
    """Read the command line."""
    parser = argparse.ArgumentParser(prog="tt-warm", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser(
        "run", help="run a Python script, or -m MODULE, or -c CODE"
    )
    sub.add_argument(
        "--timeout", type=float, help="seconds until the command is interrupted"
    )
    sub.add_argument(
        "--fresh", action="store_true", help="use a new process, as plain python does"
    )
    sub.add_argument(
        "--tree", type=Path, help="a checkout whose src comes first on the path"
    )
    sub.add_argument(
        "-m", nargs=argparse.REMAINDER, metavar="MODULE", help="run a module"
    )
    sub.add_argument("-c", nargs=argparse.REMAINDER, metavar="CODE", help="run code")
    sub.add_argument("argv", nargs=argparse.REMAINDER, metavar="SCRIPT ...")
    sub = commands.add_parser(
        "serve", help="run `vllm serve` with its engine in the warm process"
    )
    sub.add_argument("argv", nargs=argparse.REMAINDER, metavar="VLLM ARGUMENTS")
    sub = commands.add_parser(
        "compare",
        help="time changes of a source tree",
        description=compare_help,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub.add_argument(
        "--tree", type=Path, default=Path(), help="the checkout to change (this folder)"
    )
    sub.add_argument(
        "--try",
        dest="tries",
        nargs="+",
        action="append",
        default=[],
        metavar=("NAME", "EDIT"),
        help="a variant. An edit is FILE:OLD=>NEW, a patch file or another checkout",
    )
    sub.add_argument(
        "--grid",
        nargs="+",
        action="append",
        default=[],
        metavar=("EDIT", "VALUE"),
        help="a variant per value, which replaces {} in the edit",
    )
    sub.add_argument(
        "--least",
        type=_least,
        default=Least("0.3%"),
        help="the smallest change that matters, such as 0.3%% or 0.1ms",
    )
    sub.add_argument(
        "--rounds", type=int, default=4, help="the most runs of an unclear variant"
    )
    sub.add_argument(
        "--timeout",
        type=float,
        help="seconds that a run may take (three times the base's and 45 more)",
    )
    sub.add_argument("--note", default="", help="what you expect, for the history")
    sub.add_argument("--json", action="store_true")
    sub.add_argument("argv", nargs=argparse.REMAINDER, help="-- SCRIPT ARGUMENTS")
    sub = commands.add_parser("history", help="show what was compared before")
    sub.add_argument("--diffs", action="store_true")
    sub.add_argument("words", nargs="*")
    commands.add_parser("stop", help="close the card")
    commands.add_parser("status", help="show what runs")
    args = parser.parse_args()
    if args.command == "stop":
        client.stop()
        return 0
    if args.command == "status":
        print(json.dumps(client.status()))
        return 0
    if args.command == "history":
        history(args.words, diffs=args.diffs)
        return 0
    argv = args.argv[args.argv[:1] == ["--"] :]
    if args.command == "compare":
        return compare(args, argv) if argv else parser.error("nothing to run")
    if args.command == "serve":
        # vLLM and its imports change the environment before they start the engine.
        os.environ["TT_WARM_IDENTITY"] = client.identity()
        argv = ["-m", "tt_warm.serving", "serve", *args.argv]
        os.execv(sys.executable, [sys.executable, *argv])  # noqa: S606
    if args.m or args.c:
        # argparse gives the words after a `--` to `argv`, but they belong to the module or the code.
        rest = ["--", *argv] if args.argv else []
        argv = ["-m", *args.m, *rest] if args.m else ["-c", *args.c, *rest]
    if not argv:
        parser.error("nothing to run")
    if args.tree:  # as compare does for each variant
        path = [str(args.tree.resolve() / "src"), os.environ.get("PYTHONPATH", "")]
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, path))
    if args.fresh:
        client.stop()
        os.execv(sys.executable, [sys.executable, *argv])  # noqa: S606
    return client.run(argv, args.timeout)


if __name__ == "__main__":
    sys.exit(main())

"""Run Python commands on a card that stays open: `tt-warm run bench.py --steps 200`."""

import argparse
import json
import os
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
    sub.add_argument("--json", action="store_true")
    sub.add_argument("argv", nargs=argparse.REMAINDER, help="-- SCRIPT ARGUMENTS")
    commands.add_parser("stop", help="close the card")
    commands.add_parser("status", help="show what runs")
    args = parser.parse_args()
    if args.command == "stop":
        client.stop()
        return 0
    if args.command == "status":
        print(json.dumps(client.status()))
        return 0
    argv = args.argv[args.argv[:1] == ["--"] :]
    if args.command == "compare":
        return compare(args, argv) if argv else parser.error("nothing to run")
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

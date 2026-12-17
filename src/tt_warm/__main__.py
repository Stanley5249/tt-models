"""Run Python commands on a card that stays open: `tt-warm run bench.py --steps 200`."""

import argparse
import json
import os
import sys

from tt_warm import client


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
        "-m", nargs=argparse.REMAINDER, metavar="MODULE", help="run a module"
    )
    sub.add_argument("-c", nargs=argparse.REMAINDER, metavar="CODE", help="run code")
    sub.add_argument("argv", nargs=argparse.REMAINDER, metavar="SCRIPT ...")
    sub = commands.add_parser(
        "serve", help="run `vllm serve` with its engine in the warm process"
    )
    sub.add_argument("argv", nargs=argparse.REMAINDER, metavar="VLLM ARGUMENTS")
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
    if args.command == "serve":
        # vLLM and its imports change the environment before they start the engine.
        os.environ["TT_WARM_IDENTITY"] = client.identity()
        argv = ["-m", "tt_warm.serving", "serve", *args.argv]
        os.execv(sys.executable, [sys.executable, *argv])  # noqa: S606
    if args.m or args.c:
        argv = ["-m", *args.m] if args.m else ["-c", *args.c]
    if not argv:
        parser.error("nothing to run")
    if args.fresh:
        client.stop()
        os.execv(sys.executable, [sys.executable, *argv])  # noqa: S606
    return client.run(argv, args.timeout)


if __name__ == "__main__":
    sys.exit(main())

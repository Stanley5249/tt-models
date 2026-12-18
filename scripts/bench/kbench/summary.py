"""Summarize the frozen tool comparison: per-task outcomes by arm and paired differences.

Usage: pixi run python scripts/bench/kbench/summary.py > summary.md

Runs whose run.json has an "invalid" or "incident" note are listed but left out of the statistics.
"""

import json
import statistics as st
from typing import Any

from core import RUNS, outcomes
from tasks import TASKS

# (task, base run, tools run), in the order the pairs ran. Pair 1 is the cmp- runs, the rest the extension.
PAIRS = [
    ("add_norm", "cmp-01-add_norm-base", "cmp-04-add_norm-tools"),
    ("exchange_stream", "cmp-07-exchange_stream-base", "cmp-05-exchange_stream-tools"),
    ("gemma_decode", "cmp-08-gemma_decode-base", "cmp-09-gemma_decode-tools"),
    ("add_norm", "ext-02-add_norm-base", "ext-01r-add_norm-tools"),
    ("add_norm", "ext-03-add_norm-base", "ext-04-add_norm-tools"),
    ("add_norm", "ext-06-add_norm-base", "ext-05r-add_norm-tools"),
    ("add_norm", "ext-07-add_norm-base", "ext-08-add_norm-tools"),
    ("exchange_stream", "ext-09-exchange_stream-base", "ext-10-exchange_stream-tools"),
    ("exchange_stream", "ext-12-exchange_stream-base", "ext-11-exchange_stream-tools"),
    ("exchange_stream", "ext-13-exchange_stream-base", "ext-14-exchange_stream-tools"),
    ("exchange_stream", "ext-16-exchange_stream-base", "ext-15-exchange_stream-tools"),
    ("gemma_decode", "ext-18-gemma_decode-base", "ext-17-gemma_decode-tools"),
    ("gemma_decode", "ext-19-gemma_decode-base", "ext-20-gemma_decode-tools"),
    ("gemma_decode", "ext-22-gemma_decode-base", "ext-21-gemma_decode-tools"),
    ("gemma_decode", "ext-23-gemma_decode-base", "ext-24-gemma_decode-tools"),
]
TOOLS = ("tt-warm", "tt-tape")


def commands(run: str) -> list[dict[str, Any]]:
    path = RUNS / run / "commands.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def run_row(run: str) -> dict[str, Any] | None:
    d = RUNS / run
    if not (d / "grades.jsonl").exists():
        return None
    record = json.loads((d / "run.json").read_text())
    if "invalid" in record or "incident" in record:
        return None
    o = outcomes(run)
    cmds = commands(run)
    # finish sends `tt-warm stop` itself; it is not the agent's use.
    used = [
        c
        for c in cmds
        if c["argv"].startswith(TOOLS) and c["argv"].strip() != "tt-warm stop"
    ]
    device = [
        c["end"] - c["start"]
        for c in cmds
        if "pytest" in c["argv"] and "device" in c["argv"]
    ]
    return {
        **o,
        "tool_commands": len(used),
        "device_s": st.median(device) if device else None,
    }


def med(values: list[Any]) -> str:
    v = [x for x in values if x is not None]
    if not v:
        return "-"
    m = st.median(v)
    return f"{m:.4g} [{min(v):.4g}-{max(v):.4g}]" if len(v) > 1 else f"{m:.4g}"


def main() -> None:
    rows = {}
    for _, base, tools in PAIRS:
        for run in (base, tools):
            r = run_row(run)
            if r:
                rows[run] = r
    print(
        "| Task | Arm | Runs | Success | Best | Final | First correct s | First gain s | Commands | Failed | Tool commands | Runs using tools | Device test s |"
    )
    print(
        "| --- | --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |"
    )
    for task in dict.fromkeys(t for t, _, _ in PAIRS):
        for arm, i in (("base", 1), ("tools", 2)):
            rs = [rows[p[i]] for p in PAIRS if p[0] == task and p[i] in rows]
            if not rs:
                continue

            def col(k: str, rs: list[dict[str, Any]] = rs) -> str:
                return med([r[k] for r in rs])

            print(
                f"| `{task}` | {arm} | {len(rs)} | {sum(r['success'] for r in rs)}/{len(rs)} | {col('best')} | {col('final')} "
                f"| {col('first_correct_s')} | {col('first_gain_s')} | {col('commands')} | {col('failed_commands')} "
                f"| {col('tool_commands')} | {sum(r['tool_commands'] > 0 for r in rs)}/{len(rs)} | {col('device_s')} |"
            )
    print()
    print(
        "| Task | Pairs | Tools best / base best, per pair | Median ratio | Tools faster beyond noise | Base faster beyond noise |"
    )
    print("| --- | --: | --- | --: | --: | --: |")
    for task in dict.fromkeys(t for t, _, _ in PAIRS):
        ratios = [
            rows[t]["best"] / rows[b]["best"]
            for k, b, t in PAIRS
            if k == task
            and b in rows
            and t in rows
            and rows[b]["best"]
            and rows[t]["best"]
        ]
        if ratios:
            perf = TASKS[task].perf
            noise = perf.noise if perf else 0.0
            print(
                f"| `{task}` | {len(ratios)} | {', '.join(f'{r:.3f}' for r in ratios)} | {st.median(ratios):.3f} "
                f"| {sum(r < 1 - noise for r in ratios)}/{len(ratios)} | {sum(r > 1 + noise for r in ratios)}/{len(ratios)} |"
            )


if __name__ == "__main__":
    main()

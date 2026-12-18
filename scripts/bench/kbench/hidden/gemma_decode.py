"""Hidden checks of Gemma 4 decode at batch 8: fresh processes of the benchmark's own decode.py with the tree's
sources, one per hidden prompt seed; the greedy tokens must equal those of the starter, frozen in gemma_tokens.json."""

import json
import os
import subprocess
import sys
from pathlib import Path

from _common import OUT, TREE, Result, main, no_slower

DECODE = Path(__file__).resolve().parents[2] / "decode.py"
TOKENS = Path(__file__).with_name("gemma_tokens.json")
SEEDS = (7, 11)  # not the public default of 0


def body(res: Result) -> None:
    means = []
    frozen = json.loads(TOKENS.read_text()) if TOKENS.exists() else {}
    for i, seed in enumerate(SEEDS):
        out = OUT.with_name(f"decode{i}.json")
        env = {**os.environ, "PYTHONPATH": str(TREE / "src")}
        proc = subprocess.run(
            [
                sys.executable,
                str(DECODE),
                "--batches",
                "8",
                "--steps",
                "100",
                "--out",
                str(out),
            ],
            env=env,
            cwd=DECODE.parents[2],  # its cache/ holds the converted weights
            capture_output=True,
            text=True,
            timeout=900,
        )
        if proc.returncode != 0 or not out.exists():
            res.check(f"run {i}", False, (proc.stdout + proc.stderr)[-1500:])
            return
        runs = json.loads(out.read_text())
        fed = next(r for r in runs if r["mode"] == "fed")
        means.append(fed["mean_ms"])
        if str(seed) in frozen:
            want = frozen[str(seed)]
            res.check(f"tokens seed {seed}", all(r["tokens"] == want for r in runs), "")
        else:
            frozen[str(seed)] = fed["tokens"]
            TOKENS.write_text(json.dumps(frozen) + "\n")
            res.check(f"tokens seed {seed}", True, "frozen now")
    res.perf["batch8_ms"] = sum(means) / len(means)
    res.perf["batch8_runs_ms"] = means  # type: ignore[assignment]
    no_slower(res, "gemma_decode")


main(body)

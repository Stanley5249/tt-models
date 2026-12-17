"""The results that `tt-warm compare` reads."""

import json
import os
from pathlib import Path


def report(name: str, ms: list[float], output: object) -> None:
    """Tell tt-warm the time of every step and what the steps computed. Without tt-warm, do nothing."""
    if file := os.environ.get("TT_WARM_REPORT"):
        with Path(file).open("a", newline="\n") as out:
            out.write(json.dumps({"name": name, "ms": ms, "output": output}) + "\n")

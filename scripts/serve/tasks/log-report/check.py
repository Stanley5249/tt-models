"""Hidden checks of the report."""

import json
import subprocess
import sys
from pathlib import Path


def report(text):
    Path("hidden.log").write_text(text)
    out = subprocess.run(
        [sys.executable, "report.py", "hidden.log"], capture_output=True, check=True
    )
    return json.loads(out.stdout)


got = report(Path("access.log").read_text())
assert got["requests"] == 7 and got["skipped"] == 2, got
assert got["by_status"] == {"2xx": 5, "4xx": 1, "5xx": 1}, got
assert got["busiest_minute"] == "2026-03-01T09:06Z", got
assert [(s["path"], s["p95_ms"], s["count"]) for s in got["slowest"]] == [
    ("/orders/7", 1500, 2),
    ("/orders", 250, 1),
    ("/items", 40, 3),
], got

lines = [f"2026-03-01T00:00:{i:02d}Z GET /a 200 {i + 1}ms" for i in range(40)]
lines += [
    "2026-03-01T00:59:30-01:00 GET /b 302 38ms",
    "2026-03-01T01:59:30Z GET /c 100 0.038s",
]
lines += ["2026-03-01T00:00:00Z GET a 200 1ms", "2026-03-01T00:00:00Z GET /a 600 1ms"]
lines += ["2026-03-01T00:00:00Z GET /a 200 1m", "2026-03-01T00:00:00 GET /a 200 1ms"]
got = report("\n".join(lines) + "\n\n")
assert got["requests"] == 42 and got["skipped"] == 4, got
assert [s["path"] for s in got["slowest"]] == ["/a", "/b", "/c"], got
assert all(abs(s["p95_ms"] - 38) < 1e-6 for s in got["slowest"]), got
assert got["busiest_minute"] == "2026-03-01T00:00Z", got
got = report("")
assert got["requests"] == 0 and got["busiest_minute"] is None, got
assert got["slowest"] == [] and got["by_status"] == {}, got

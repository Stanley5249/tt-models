"""Hidden checks of the new options."""

import json
import subprocess
import sys
from pathlib import Path


def run(*args):
    return subprocess.run(
        [sys.executable, "csvdiff.py", *args], capture_output=True, text=True
    )


def put(name, *lines):
    Path(name).write_text("\n".join(lines) + "\n")


put("h1.csv", "id,name,qty", "1,a,5", "2,b,6", "3,c,7")
put("h2.csv", "id,name,qty", "2,b,8", "3,c,7", "4,d,9")
r = run("h1.csv", "h2.csv")
assert (r.returncode, r.stdout) == (1, "- 1\n~ 2 qty: 6 -> 8\n+ 4\n"), r
r = run("h1.csv", "h1.csv")
assert (r.returncode, r.stdout) == (0, ""), r
r = run("--json", "h1.csv", "h2.csv")
assert r.returncode == 1 and json.loads(r.stdout) == {
    "added": [{"id": "4", "name": "d", "qty": "9"}],
    "removed": [{"id": "1", "name": "a", "qty": "5"}],
    "changed": [{"key": {"id": "2"}, "changes": {"qty": ["6", "8"]}}],
}, r
r = run("h1.csv", "h1.csv", "--json")
assert r.returncode == 0, r
assert json.loads(r.stdout) == {"added": [], "removed": [], "changed": []}, r

put("k1.csv", "shop,day,sum", "x,1,5", "x,2,6", "y,1,7")
put("k2.csv", "shop,day,sum", "x,1,5", "x,2,9", "y,2,7")
r = run("--key", "shop", "--key", "day", "--json", "k1.csv", "k2.csv")
assert r.returncode == 1 and json.loads(r.stdout) == {
    "added": [{"shop": "y", "day": "2", "sum": "7"}],
    "removed": [{"shop": "y", "day": "1", "sum": "7"}],
    "changed": [{"key": {"shop": "x", "day": "2"}, "changes": {"sum": ["6", "9"]}}],
}, r
for args in (["--key", "shop"], [], ["--key", "nope"]):
    r = run(*args, "k1.csv", "k2.csv")
    assert r.returncode == 2 and r.stderr and not r.stdout, (args, r)
    assert "Traceback" not in r.stderr, r
assert "--key" in Path("README.md").read_text()
r = subprocess.run([sys.executable, "-m", "unittest"], capture_output=True, text=True)
assert r.returncode == 0 and "Ran 0" not in r.stderr, r

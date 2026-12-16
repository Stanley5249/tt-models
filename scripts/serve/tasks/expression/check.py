"""Hidden checks of the calculator."""

import re
import subprocess
import sys
from pathlib import Path

from calc import CalcError, evaluate

GOOD = {
    "1 + 2 * 3": 7,
    "(1 + 2) * 3": 9,
    "-2^2": -4,
    "2^3^2": 512,
    "2^-1": 0.5,
    "2 ^ - 2 ^ 2": 2**-4,
    "--3": 3,
    "2--3": 5,
    "-7 % 3": 2,
    "7 / 2 / 2": 1.75,
    "10 - 4 - 3": 3,
    ".5 + 1. + 1e-3": 1.501,
    "2*-3": -6,
    "min(3, 1 + 1, 4) + max(5)": 7,
    "sqrt(abs(-16))": 4,
    "x * y_2": 12,
    "min + min(min, 9)": 4,
    " ( ( 2 ) ) ": 2,
}
names = {"x": 3, "y_2": 4, "min": 2}
for text, want in GOOD.items():
    got = evaluate(text, names)
    assert isinstance(got, float) and abs(got - want) < 1e-9, (text, got, want)
BAD = ["", " ", "1 +", "* 2", "(1", "1)", "1 2", "z", "max()", "sqrt(1, 2)", "sqrt(-1)"]
BAD += [
    "1/0",
    "1%0",
    "foo(1)",
    "1..2",
    "max(1,)",
    "2x",
    "$",
    "sqrt",
    "1e999*0",
    "10^400",
    "(-8)^.5",
    "0^-1",
]
for text in BAD:
    try:
        got = evaluate(text)
    except CalcError:
        continue
    raise AssertionError((text, got))
assert not re.search(r"\b(eval|exec)\(|\bast\b", Path("calc.py").read_text())
subprocess.run([sys.executable, "-m", "unittest", "test_calc"], check=True)

"""The warm runner, without a card."""

import json
import os
import random
import socket
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tt_warm import client, deadline, decide, hang, kernels
from tt_warm.compare import Comparison
from tt_warm.interpreter import Interpreter
from tt_warm.variants import EditError, Variant, grid, make

# -- kernels ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def tree(root: Path, **files: str) -> Path:
    for name, text in files.items():
        file = root / name.replace("__", "/").replace("_hpp", ".hpp").replace(
            "_cpp", ".cpp"
        )
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    return root


def test_equal_kernels_of_two_trees_share_a_path(tmp_path: Path):
    files = {
        "ops__k_cpp": '#include "../common/a.hpp"\n#include <cstdint>\n',
        "common__a_hpp": '#  include "b.hpp"\n',
        "common__b_hpp": "int b;\n",
        "common__other_hpp": "int other;\n",
    }
    one = kernels.freeze(tree(tmp_path / "one", **files) / "ops/k.cpp")
    two = kernels.freeze(tree(tmp_path / "two", **files) / "ops/k.cpp")
    assert one == two
    assert (one.parent / "../common/b.hpp").read_text() == "int b;\n"
    assert not (one.parent / "../common/other.hpp").exists()


def test_an_edit_of_an_indirect_header_gives_a_new_path(tmp_path: Path):
    root = tree(
        tmp_path, k_cpp='#include "a.hpp"\n', a_hpp='#include "b.hpp"\n', b_hpp="1"
    )
    before = kernels.freeze(root / "k.cpp")
    (root / "b.hpp").write_text("2")
    after = kernels.freeze(root / "k.cpp")
    assert before != after
    assert (
        before.with_name("b.hpp").read_text(),
        after.with_name("b.hpp").read_text(),
    ) == ("1", "2")


def test_a_header_that_a_macro_names_takes_all_neighbors(tmp_path: Path):
    root = tree(tmp_path, k_cpp="#include CONFIG\n", any_hpp="int x;\n")
    assert kernels.freeze(root / "k.cpp").with_name("any.hpp").exists()


# -- variants --------------------------------------------------------------------------


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    return tree(tmp_path / "base", src__p__m_hpp="depth = 3;\nwide = 3;\n")


def test_edits_change_the_copy_alone(checkout: Path, tmp_path: Path):
    [variant] = grid("p/m.hpp:depth = 3=>depth = {}", ["5"])
    diff = make(variant, checkout, tmp_path / "copy")
    assert variant.name == "depth = 5"
    assert (tmp_path / "copy/src/p/m.hpp").read_text() == "depth = 5;\nwide = 3;\n"
    assert (checkout / "src/p/m.hpp").read_text().startswith("depth = 3")
    assert "+depth = 5;" in diff


def test_a_patch_file_is_an_edit(checkout: Path, tmp_path: Path):
    patch = tmp_path / "x.patch"
    patch.write_text(
        "--- a/src/p/m.hpp\n+++ b/src/p/m.hpp\n@@ -1,2 +1,2 @@\n depth = 3;\n-wide = 3;\n+wide = 4;\n"
    )
    make(Variant("x", (str(patch),)), checkout, tmp_path / "copy")
    assert "wide = 4" in (tmp_path / "copy/src/p/m.hpp").read_text()


@pytest.mark.parametrize(
    "edit", ["m.hpp:3=>4", "m.hpp:absent=>4", "none.hpp:depth=>x", "m.hpp", "m.hpp:=>4"]
)
def test_an_edit_that_does_not_fit_is_an_error(
    edit: str, checkout: Path, tmp_path: Path
):
    with pytest.raises(EditError):
        make(Variant("x", (edit,)), checkout, tmp_path / "copy")


# -- decisions -------------------------------------------------------------------------


def noisy(
    rng: random.Random, offset: float, spread: float, runs: int
) -> list[list[float]]:
    moved = [rng.gauss(offset, spread) for _ in range(runs)]
    return [[10 + m + rng.gauss(0, 0.05) for _ in range(60)] for m in moved]


@pytest.mark.parametrize("real", [-0.3, 0.0, 0.3])
def test_verdicts_are_seldom_wrong(real: float):
    """With twice the usual spread, a wrong side is rare whatever the number of runs."""
    rng = random.Random(1)
    wrong = 0
    for _ in range(400):
        for runs in (1, 2, 4):
            found = decide.change(
                noisy(rng, 0, 0.02, runs + 1), noisy(rng, real, 0.02, runs)
            )
            verdict = found.verdict(0.03)
            wrong += verdict not in {
                "unclear",
                {-0.3: "faster", 0.0: "same", 0.3: "slower"}[real],
            }
    assert wrong <= 12  # of 1200


@pytest.mark.parametrize("text", ["2%", "2", "0.2ms"])
def test_the_smallest_change_has_a_unit(text: str):
    assert decide.Least(text).ms(10) == pytest.approx(0.2)


def test_one_slow_step_is_no_change():
    base = [[10.0] * 60] * 2
    assert decide.change(base, [[10.0] * 59 + [500.0]]).verdict(0.03) == "same"


# -- comparisons -----------------------------------------------------------------------


def fake_run(env: dict[str, str], log: Path, limit: float) -> int:
    """A benchmark whose step takes as many ms as `depth`."""
    assert limit > 0
    source = Path(env["PYTHONPATH"].split(os.pathsep)[0]) / "p/m.hpp"
    text = source.read_text()
    log.write_text("noise\nkernel.cpp:3: error: no such depth\nmore\n")
    if "bad" in text:
        return 1
    if "wide = 5" in text:  # only the first case works
        row = {"name": "x", "ms": [4.0] * 50, "output": False}
        Path(env["TT_WARM_REPORT"]).write_text(json.dumps(row) + "\n")
        return 1
    depth = float(text.split("depth = ")[1].split(";")[0])
    steps = 49 if "wide = 9" in text else 50
    row = {"name": "x", "ms": [depth] * steps, "output": "wide = 3" in text}
    Path(env["TT_WARM_REPORT"]).write_text(json.dumps(row) + "\n")
    return 0


def test_a_comparison_judges_every_variant(checkout: Path):
    comparison = Comparison(checkout, fake_run, least=decide.Least("0.3%"))
    comparison.go(
        [
            *grid("m.hpp:depth = 3=>depth = {}", ["4", "2", "bad"]),
            Variant("output", ("m.hpp:wide = 3=>wide = 4",)),
            Variant("nothing"),
            Variant("half", ("m.hpp:wide = 3=>wide = 5",)),
            Variant("short", ("m.hpp:wide = 3=>wide = 9",)),
        ],
        rounds=4,
    )
    half = [row["verdict"] for row in comparison.rows() if row["variant"] == "half"]
    assert half == ["failed", "slower"]
    rows = {row["variant"]: row for row in comparison.rows()}
    assert rows["depth = 4"]["verdict"] == "slower"
    assert rows["depth = 2"]["verdict"] == "faster"
    assert rows["depth = bad"]["verdict"] == "failed"
    assert "error: no such depth" in rows["depth = bad"]["note"]
    assert rows["short"]["verdict"] == "failed"
    assert rows["output"]["note"] == "OUTPUT DIFFERS"
    assert (rows["nothing"]["verdict"], rows["nothing"]["note"]) == (
        "same",
        "no difference from the base",
    )
    comparison.close()


# -- the interpreter -------------------------------------------------------------------


def request(tmp_path: Path, *argv: str, **env: str) -> dict[str, object]:
    return {"argv": list(argv), "cwd": str(tmp_path), "env": env}


@pytest.fixture
def interpreter(monkeypatch: pytest.MonkeyPatch) -> Iterator[Interpreter]:
    for name in ("argv", "path"):
        monkeypatch.setattr(sys, name, list(getattr(sys, name)))
    monkeypatch.setattr(os, "environ", os.environ)
    before, folder = dict(os.environ), Path.cwd()
    yield Interpreter()
    os.environ.clear()
    os.environ.update(before)
    os.chdir(folder)


def test_a_run_sees_edits_and_its_own_arguments(
    interpreter: Interpreter, tmp_path: Path, capfd: pytest.CaptureFixture[str]
):
    (tmp_path / "main.py").write_text(
        "import atexit, helper, os, sys\n"
        "atexit.register(print, 'end')\n"
        "print(helper.X, sys.argv[1:], os.environ['A'], flush=True)\nsys.exit(3)\n"
    )
    for value in ("1", "'two'"):
        (tmp_path / "helper.py").write_text(f"X = {value}\n")
        code = interpreter.run(
            request(tmp_path, str(tmp_path / "main.py"), "a", A=value)
        )
        interpreter.clean()
        assert code == 3
        assert "helper" not in sys.modules
    assert capfd.readouterr().out == "1 ['a'] 1\nend\ntwo ['a'] 'two'\nend\n"


def test_errors_and_ends_give_exit_codes(interpreter: Interpreter, tmp_path: Path):
    for code, wanted in (("1 / 0", 1), ("raise SystemExit('why')", 1), ("pass", 0)):
        assert interpreter.run(request(tmp_path, "-c", code)) == wanted


def test_an_edit_of_a_class_that_a_package_keeps_needs_a_new_process(
    interpreter: Interpreter, tmp_path: Path
):
    (tmp_path / "free.py").write_text("class A: pass\n")
    (tmp_path / "held.py").write_text("class B: pass\n")
    code = "import free, held, json; json.registry = held.B"
    assert interpreter.run(request(tmp_path, "-c", code)) == 0
    interpreter.clean()
    (tmp_path / "free.py").write_text("class A: x = 1\n")
    assert not interpreter.outdated()
    (tmp_path / "held.py").write_text("class B: x = 1\n")
    assert interpreter.outdated() == str(tmp_path / "held.py")
    del vars(json)["registry"]


def test_settings_do_not_reach_the_next_run(interpreter: Interpreter, tmp_path: Path):
    code = (
        "import logging, signal, torch, ttnn\n"
        "torch.set_default_dtype(torch.float64)\ntorch.set_grad_enabled(False)\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\nlogging.disable()\n"
        "ttnn.from_torch = None\n"
    )
    assert interpreter.run(request(tmp_path, "-c", code)) == 0
    interpreter.clean()
    code = (
        "import logging, signal, torch, ttnn\n"
        "assert torch.zeros(1).dtype == torch.float32 and torch.is_grad_enabled()\n"
        "assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL\n"
        "assert logging.getLogger().isEnabledFor(logging.ERROR) and ttnn.from_torch\n"
    )
    assert interpreter.run(request(tmp_path, "-c", code)) == 0


def test_a_thread_that_stays_needs_a_new_process(
    interpreter: Interpreter, tmp_path: Path
):
    code = (
        "import sys, threading\nsys.stop = threading.Event()\n"
        "threading.Thread(target=sys.stop.wait, name='poll', daemon=True).start()"
    )
    assert interpreter.run(request(tmp_path, "-c", code)) == 0
    with pytest.raises(RuntimeError, match="poll"):
        interpreter.clean()
    vars(sys).pop("stop").set()


# -- client and deadlines --------------------------------------------------------------


def test_a_question_leaves_before_the_answers_are_read():
    mine, worker = socket.socketpair()
    with mine, worker:
        answers = client.ask({"do": "status"}, mine)
        assert json.loads(worker.recv(100)) == {"do": "status"}
        worker.sendall(b'{"running": null}\n')
        assert next(answers) == {"running": None}


def test_a_deadline_waits_for_the_earliest_end(monkeypatch: pytest.MonkeyPatch):
    armed: list[float | None] = []

    def arm(left: float, **_: object) -> None:
        armed.append(round(left))

    monkeypatch.setattr(deadline, "_ends", {})
    monkeypatch.setattr(deadline.faulthandler, "dump_traceback_later", arm)
    monkeypatch.setattr(
        deadline.faulthandler, "cancel_dump_traceback_later", lambda: armed.append(None)
    )
    clock = iter([0, 0, 5, 5, 5, 5, 5, 5])
    monkeypatch.setattr(deadline.time, "monotonic", lambda: next(clock))
    deadline.start("first")  # ends at 8
    deadline.start("second")  # 5 s later it ends at 13, so the first still counts
    deadline.cancel("first")
    deadline.cancel("second")
    assert armed == [8, 3, 8, None]


# -- hang reports ------------------------------------------------------------------

TRIAGE = """dump_callstacks.py:
  Device 0: eth [1-6 (e0,9)]: erisc: PC 0xFFC01558 was not in range of any provided ELF files.
Dev,Loc,RiscV,NEO,Kernel ID,Kernel Name,Subdevice,Go Message,Preload,Waypoint,PC,Kernel Callstack
0,"1-1 (0,0)",trisc0,N/A,164,k_compute,0,GO,True,X,0x196c4,"\\n#0 0x000196C4 in ckernel::reg_read () at ./ckernel.h 433:5\\n#1 ckernel::cb_wait_front () at ./cb_api.h 44:59\\n#2 kernel_main () at COPY 2:22\\n#3 run_kernel () at ./trisc.cc 1:1"
0,"2-1 (1,0)",trisc0,N/A,164,k_compute,0,GO,True,X,0x196d0,"\\n#0 0x000196D0 in llk_wait_tiles () at ./llk_io_unpack.h 80:53\\n#1 ckernel::cb_wait_front () at ./cb_api.h 44:59\\n#2 kernel_main () at COPY 2:22"
0,"1-1 (0,0)",ncrisc,N/A,162,k_reader,0,GO,True,X,0x5b20,"\\n#0 0x00005B20 in wait_for_brisc_notification () at ./ncrisc.cc 1:1"

dump_circular_buffers.py:
Dev,Loc,CB,Kind,Address,Size,Page Size,Size (pages),Pushed,Popped,Occupancy
0,"1-1 (0,0)",1,local,0x3da60,8192,2048,4,4,0,4
0,"1-1 (0,0)",2,local,0x3fa60,320,320,1,0,0,0
0,"2-1 (1,0)",1,local,0x3da60,8192,2048,4,4,0,4
"""


def test_a_hang_report_names_the_source_line(tmp_path: Path):
    copy = tmp_path / "tt-warm/kernels/0123/copy.cpp"
    copy.parent.mkdir(parents=True)
    copy.write_text("void kernel_main() {\n    cb_wait_front(CB_TAPS, TAPS + 1);\n}\n")
    tables = hang._sections(TRIAGE.replace("COPY", str(copy)))
    sources = {hang._key(str(copy)): (str(copy), "src/k_compute.cpp")}
    waits = hang.waits(tables["dump_callstacks"], sources)
    assert [(w.kernel, w.where, w.line, len(w.cores)) for w in waits] == [
        (
            "k_compute",
            "src/k_compute.cpp:2 in cb_wait_front",
            "cb_wait_front(CB_TAPS, TAPS + 1);",
            2,
        ),
        (
            "k_reader",
            "outside a kernel, in wait_for_brisc_notification: finished, or not started",
            "",
            1,
        ),
    ]
    buffers = hang.buffers(tables["dump_circular_buffers"])
    assert buffers == [
        (
            "CB 1 holds 4 of 4 pages (4 pushed, 0 popped)",
            ["0:1-1 (0,0)", "0:2-1 (1,0)"],
        )
    ]


def test_a_hang_report_groups_semaphores():
    rows = [
        {
            "Dev": "0",
            "Loc": f"{x}-1 ({x},0)",
            "Kind": "program",
            "Id": "0",
            "Value": "7",
            "Initial": "0",
        }
        for x in range(3)
    ]
    assert hang.semaphores(rows) == [
        ("semaphore 0 is 7 (set to 0)", [hang._core(r) for r in rows])
    ]

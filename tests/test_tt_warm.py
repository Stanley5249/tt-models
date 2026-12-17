"""The warm runner, without a card."""

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tt_warm import kernels
from tt_warm.interpreter import Interpreter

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

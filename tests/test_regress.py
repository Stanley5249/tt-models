import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest


def test_regression_exit(monkeypatch, tmp_path):
    """Keep the later measurements after a failed check, but fail the suite."""
    script = Path(__file__).parents[1] / "scripts/serve/regress.py"
    monkeypatch.setattr(sys, "argv", [str(script), str(tmp_path)])
    (tmp_path / "quality.json").write_text('{"retrieval": {"stale": true}}')

    def run(args, **_kwargs):
        failed = args[1].endswith(("serve_check.py", "quality.py"))
        return subprocess.CompletedProcess(
            args, int(failed), "FAIL" if failed else "{}", ""
        )

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(script), run_name="__main__")
    assert exc.value.code == 1
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["failed"] == ["serve_check", "quality"]
    assert "quality" not in result
    assert result["coexist"] == {}

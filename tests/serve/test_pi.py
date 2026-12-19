"""Checks for the Pi provider in scripts/serve/pi/models.json.

The host check compares each model with its `serve-*` recipe. The live check runs Pi
against a running server: run it with `pytest -m server -k pi --serve-model <name>`.
It edits a file with thinking on and off, so the server must accept each setting Pi sends
and parse its tool calls. It does not check for thinking text: Gemma 4 sometimes skips
thinking when it is on and thinks when it is off. Pi exits 0 even when the server returns
an error, so the check reads the edited file.
"""

import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parents[2]
PROVIDER = "tt-vllm"
PROMPT = "Read secret.txt and replace TODO in answer.txt with its contents."


def provider() -> dict[str, Any]:
    path = ROOT / "scripts" / "serve" / "pi" / "models.json"
    return json.loads(path.read_text())["providers"][PROVIDER]


def models() -> dict[str, dict[str, Any]]:
    return {m["id"]: m for m in provider()["models"]}


def flag(command: str, name: str) -> str:
    match = re.search(rf"{name} \"?([^\s\"]+)", command)
    assert match, f"{name} is missing from {command!r}"
    return match.group(1)


def test_each_served_model_has_its_context_window() -> None:
    just = shutil.which("just") or pytest.skip("just is not installed")

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603 - our own recipes
            [just, *args], cwd=ROOT, capture_output=True, text=True, check=True
        )

    # A dry run prints the command, with default arguments, on stderr.
    names = run("--summary").stdout.split()
    commands = [run("--dry-run", n).stderr for n in names if n.startswith("serve-")]
    served = {
        flag(c, "--served-model-name"): int(flag(c, "--max-model-len"))
        for c in commands
    }
    assert {name: m["contextWindow"] for name, m in models().items()} == served


def run_pi(
    tmp_path: Path, config: pytest.Config, model: str, thinking: str
) -> list[dict[str, Any]]:
    """Run Pi once in tmp_path/work with only the reference provider; return its messages."""
    pi = shutil.which("pi") or pytest.skip("pi is not installed")
    entry = provider()
    entry["baseUrl"] = config.getoption("--serve-url").rstrip("/") + "/v1"
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "models.json").write_text(json.dumps({"providers": {PROVIDER: entry}}))
    done = subprocess.run(  # noqa: S603 - the installed Pi
        [
            *(pi, "--agent-dir", str(agent), "--offline", "--no-session"),
            *("--no-extensions", "--no-skills", "--tools", "read,edit,write"),
            *("--model", f"{PROVIDER}/{model}", "--thinking", thinking),
            *("--mode", "json", "-p", PROMPT),
        ],
        cwd=tmp_path / "work",
        stdin=subprocess.DEVNULL,  # Pi reads a prompt from it, and `pytest -s` leaves it open
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    events = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    return [m for e in events if e["type"] == "agent_end" for m in e["messages"]]


@pytest.mark.server
@pytest.mark.parametrize("thinking", [True, False])
def test_pi_edits_a_file(
    tmp_path: Path, pytestconfig: pytest.Config, *, thinking: bool
) -> None:
    name = pytestconfig.getoption("--serve-model")
    levels = models()[name].get("thinkingLevelMap", {})
    # The first level the model offers: a null in the map hides it.
    level = next(lv for lv in ("high", "medium") if levels.get(lv, lv))
    work = tmp_path / "work"
    work.mkdir()
    secret = uuid.uuid4().hex[:12]
    (work / "secret.txt").write_text(secret + "\n")
    (work / "answer.txt").write_text("TODO\n")

    messages = run_pi(tmp_path, pytestconfig, name, level if thinking else "off")

    assert (work / "answer.txt").read_text().strip() == secret, messages[-1]

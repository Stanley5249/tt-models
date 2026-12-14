"""Checks for the Pi provider in scripts/serve/pi/models.json.

The host checks compare each model with its `serve-*` recipe and with the chat template
arguments the model accepts. The live check runs Pi against a running server: run it with
`pytest -m server -k pi --serve-model <name>` while that model's server runs.
"""

import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parents[2]
MODELS = ROOT / "scripts" / "serve" / "pi" / "models.json"
PROVIDER = "tt-vllm"
# Values each chat template argument accepts from a thinking level, per the model cards.
# Gemma 4 switches thinking on or off, so its levels send no value of their own. Qwen4 takes
# reasoning_effort "off", "low", "high" or "xhigh".
TEMPLATE_VALUES = {
    "enable_thinking": set[str](),
    "reasoning_effort": {"off", "low", "high", "xhigh"},
}


def provider() -> dict[str, Any]:
    return json.loads(MODELS.read_text())["providers"][PROVIDER]


def models() -> dict[str, dict[str, Any]]:
    return {m["id"]: m for m in provider()["models"]}


def recipes() -> dict[str, str]:
    """Each serve recipe's command with its default arguments."""
    just = shutil.which("just") or pytest.skip("just is not installed")

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603 - our own recipes
            [just, *args], cwd=ROOT, capture_output=True, text=True, check=True
        )

    names = run("--summary").stdout.split()
    # A dry run prints the command on stderr.
    return {n: run("--dry-run", n).stderr for n in names if n.startswith("serve-")}


def flag(command: str, name: str) -> str:
    match = re.search(rf"{name} \"?([^\s\"]+)", command)
    assert match, f"{name} is missing from {command!r}"
    return match.group(1)


def test_each_served_model_has_its_context_window() -> None:
    served = {
        flag(command, "--served-model-name"): int(flag(command, "--max-model-len"))
        for command in recipes().values()
    }
    entries = models()
    assert entries.keys() == served.keys()
    for name, length in served.items():
        assert entries[name]["contextWindow"] == length, name
        assert entries[name]["maxTokens"] <= length, name


@pytest.mark.parametrize("name", sorted(models()))
def test_thinking_goes_through_the_chat_template(name: str) -> None:
    model = models()[name]
    compat = model["compat"]
    assert model["reasoning"] is True
    # The servers render the chat template, so Pi must not use OpenAI's developer role or
    # top-level reasoning_effort.
    assert compat["supportsDeveloperRole"] is False
    assert compat["supportsReasoningEffort"] is False
    assert compat["thinkingFormat"] == "chat-template"
    ((argument, value),) = compat["chatTemplateKwargs"].items()
    allowed = TEMPLATE_VALUES[argument]
    levels: dict[str, str | None] = model.get("thinkingLevelMap", {})
    assert value == {"$var": "thinking.effort" if allowed else "thinking.enabled"}
    for level, sent in levels.items():
        assert sent is None or sent in allowed, (level, sent)
    # Thinking can always be turned off.
    assert levels.get("off", "off") == "off"
    hidden = {level for level, sent in levels.items() if sent is None}
    assert not hidden & model.get("samplingParamsByThinkingLevel", {}).keys()


def thinking_level(model: dict[str, Any]) -> str:
    levels = model.get("thinkingLevelMap", {})
    return next(level for level in ("high", "medium") if levels.get(level, level))


def run_pi(
    tmp_path: Path, config: pytest.Config, model: str, thinking: str, prompt: str
) -> list[dict[str, Any]]:
    """Run Pi once in tmp_path with only the reference provider; return its JSON events."""
    pi = shutil.which("pi")
    if pi is None:
        pytest.skip("pi is not installed")
    entry = provider()
    entry["baseUrl"] = config.getoption("--serve-url").rstrip("/") + "/v1"
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "models.json").write_text(
        json.dumps({"providers": {PROVIDER: entry}}), newline="\n"
    )
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    done = subprocess.run(  # noqa: S603 - the installed Pi
        [
            pi,
            "--agent-dir",
            str(agent),
            "--offline",
            "--no-session",
            "--no-extensions",
            "--no-skills",
            "--model",
            f"{PROVIDER}/{model}",
            "--thinking",
            thinking,
            "--tools",
            "read,edit,write,bash",
            "--mode",
            "json",
            "-p",
            prompt,
        ],
        cwd=work,
        env={**os.environ, "PI_OFFLINE": "1"},
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return [json.loads(line) for line in done.stdout.splitlines() if line.strip()]


def finished(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The final messages, in order."""
    settled = [e for e in events if e["type"] == "agent_settled"]
    assert settled
    assert not settled[-1]["aborted"]
    return [e["message"] for e in events if e["type"] == "message_end"]


def blocks(messages: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [
        block
        for m in messages
        if m["role"] == "assistant"
        for block in m["content"]
        if block["type"] == kind
    ]


@pytest.mark.server
def test_pi_reads_edits_and_runs_with_thinking(
    tmp_path: Path, pytestconfig: pytest.Config
) -> None:
    name = pytestconfig.getoption("--serve-model")
    work = tmp_path / "work"
    work.mkdir()
    secret = uuid.uuid4().hex[:12]
    (work / "secret.txt").write_text(secret + "\n")
    (work / "answer.txt").write_text("TODO\n")
    (work / "check.py").write_text(
        "from pathlib import Path\n"
        "ok = Path('answer.txt').read_text().strip() == Path('secret.txt').read_text().strip()\n"
        "print('CHECK PASSED' if ok else 'CHECK FAILED')\n"
    )
    events = run_pi(
        tmp_path,
        pytestconfig,
        name,
        thinking_level(models()[name]),
        "Read secret.txt, replace TODO in answer.txt with its value, then run "
        "`python3 check.py` and report what it prints.",
    )
    messages = finished(events)
    assert (work / "answer.txt").read_text().strip() == secret
    assert any(block["thinking"].strip() for block in blocks(messages, "thinking"))
    tools = {block["name"] for block in blocks(messages, "toolCall")}
    assert {"read", "bash"} <= tools, tools
    assert tools & {"edit", "write"}, tools
    # An agent may retry a failed call, but each tool it used must succeed once.
    succeeded = {
        m["toolName"]
        for m in messages
        if m["role"] == "toolResult" and not m["isError"]
    }
    assert tools <= succeeded, tools - succeeded
    final = messages[-1]
    assert final["role"] == "assistant"
    assert final["stopReason"] == "stop"
    assert "CHECK PASSED" in "".join(b["text"] for b in blocks([final], "text"))


@pytest.mark.server
def test_pi_without_thinking_gets_no_thinking(
    tmp_path: Path, pytestconfig: pytest.Config
) -> None:
    events = run_pi(
        tmp_path,
        pytestconfig,
        pytestconfig.getoption("--serve-model"),
        "off",
        "Reply with the single word OK.",
    )
    messages = finished(events)
    assert not any(b["thinking"].strip() for b in blocks(messages, "thinking"))
    assert messages[-1]["stopReason"] == "stop"

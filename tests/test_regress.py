import json
import sys
from pathlib import Path

import pytest
import suite
import torch


def run(kl: float, tok_s: list[float], facts: int) -> dict:
    return {
        "kl": {"short": {"4": {"kl": kl, "top1": 0.89, "positions": 337}}},
        "replay": {"fix-bug": [{"overall_tok_s": t, "decode_tok_s": t} for t in tok_s]},
        "quality": {
            "retrieval": {"32768": {"facts": facts, "chains": 16}, "seconds": 9},
            "math": {"seeds": {"0": {"correct": 23}, "1": {"correct": 22}}},
            "coding": {"passed": 9, "of": 10},
        },
    }


def test_metrics_take_replay_medians_and_skip_timings():
    m = suite.metrics(run(0.0648, [83.0, 88.0, 84.0], 143))
    assert m["replay.fix-bug.overall_tok_s"] == 84.0
    assert m["quality.retrieval.32768.facts"] == 143
    assert m["quality.math"] == 22.5
    assert not any("seconds" in k for k in m)


def test_compare_flags_only_changes_beyond_tolerance():
    base = run(0.0648, [84.0], 143)
    assert suite.compare(run(0.0650, [82.0], 142), base, "quick") == []
    worse = suite.compare(run(0.0670, [80.0], 141), base, "quick")
    assert worse == [
        "kl.short.w4",
        "quality.retrieval.32768.facts",
        "replay.fix-bug.decode_tok_s",
        "replay.fix-bug.overall_tok_s",
    ]


@pytest.mark.parametrize(
    ("mode", "keep"),
    [
        ("identical", False),
        ("keep", True),
        ("failed", True),
        ("changed", True),
        ("shifted", True),
    ],
)
def test_qwen4_logit_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, keep: bool
):
    base = tmp_path / "base"
    out = tmp_path / "candidate"

    def fake_kl(self: suite.Suite, texts: dict[str, list[str]]) -> None:
        assert texts == {"short": ["4"]}
        self.results.update(run(0.0648, [83.0], 143))
        values = [1.0, 2.0]
        if self.out == out:
            if mode == "failed":
                self.failed.append("kl-short")
            elif mode == "changed":
                values = [2.0, 1.0]
            elif mode == "shifted":
                values = [2.0, 3.0]
        torch.save(
            [{"ids": torch.tensor([1]), "logits": torch.tensor([values])}],
            self.out / "logits-short.pt",
        )

    monkeypatch.setattr(suite.Suite, "kl", fake_kl)
    monkeypatch.setattr(sys, "argv", ["suite.py", "kl", str(base)])
    suite.main()
    args = ["suite.py", "kl", str(out), "--baseline", str(base)]
    if mode == "keep":
        args.append("--keep-logits")
    monkeypatch.setattr(sys, "argv", args)
    if mode in {"changed", "failed"}:
        with pytest.raises(SystemExit, match="1"):
            suite.main()
    else:
        suite.main()
    assert (base / "logits-short.pt").exists()
    assert (out / "logits-short.pt").exists() == keep
    assert "short" in json.loads((out / "results.json").read_text())["same_logits"]


def test_reject_stale_output_and_incomplete_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    old = tmp_path / "results.json"
    old.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["suite.py", "kl", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        suite.main()
    assert old.read_text() == "{}"
    monkeypatch.setattr(
        sys,
        "argv",
        ["suite.py", "kl", str(tmp_path / "new"), "--baseline", str(tmp_path)],
    )
    with pytest.raises(SystemExit, match="2"):
        suite.main()
    assert not (tmp_path / "new").exists()

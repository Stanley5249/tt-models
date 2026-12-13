import suite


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

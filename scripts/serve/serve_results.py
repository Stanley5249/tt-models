"""The files the serve scripts write with `--out`."""

from typing import TypedDict

from pydantic import TypeAdapter


class Request(TypedDict):
    """One replayed request."""

    prompt: int
    output: int
    captured: int  # output tokens in the recorded session
    ttft: float
    total: float
    kept: (
        bool | None
    )  # whether the next request could reuse this reply; None for the last
    decode_tps: float | None


class Replay(TypedDict):
    session: str
    requests: list[Request]


class Retrieval(TypedDict):
    """The sums over seeds at one length."""

    facts: int
    chains: int
    of: list[int]  # [facts, chains]
    first_s: float


class RetrievalRun(TypedDict):
    """One length and seed."""

    length: int
    seed: int
    prompt_tokens: int
    first_s: float
    turn_s: float
    facts: int
    chains: int
    missed_depths: list[float]


class Seed(TypedDict):
    correct: int
    mean_tokens: int


class Math(TypedDict):
    of: int
    mean_correct: float
    seeds: dict[str, Seed]
    seconds: int


class Passed(TypedDict):
    passed: int
    of: int


class Quality(TypedDict, total=False):
    # each length as a string, then "rows" and "seconds"; the suite drops "rows"
    retrieval: dict[str, Retrieval | list[RetrievalRun] | int]
    math: Math
    coding: Passed
    tools: Passed
    seconds: int


class Coexist(TypedDict):
    long_tokens: int
    long_ttft_s: float
    long_steps_s: float
    short_steps_s_before: float
    short_steps_s_during: float
    short_max_gap_s: float | None


REPLAY = TypeAdapter(Replay)
QUALITY = TypeAdapter(Quality)
COEXIST = TypeAdapter(Coexist)

"""The files the accuracy scripts write with `--out`."""

from typing import Any, NotRequired, TypedDict

from pydantic import TypeAdapter


class KL(TypedDict):
    """Mean KL and top-1 agreement against the reference."""

    positions: int
    kl: float
    kl_p99: NotRequired[float]  # qwen4_kl.py only
    top1: float


class Metrics(TypedDict):
    """One position of compare.py."""

    pcc: float
    top1: bool
    top5_overlap: int
    kl: float


class Row(Metrics):
    offset: int
    pos: int
    sec: NotRequired[float]  # decode steps only


class Compare(TypedDict):
    args: dict[str, Any]
    rows: list[Row]


# qwen4_kl.py: one entry per width, or per "width/prefill"
KL_BY_WIDTH = TypeAdapter(dict[str, KL])
COMPARE = TypeAdapter(Compare)

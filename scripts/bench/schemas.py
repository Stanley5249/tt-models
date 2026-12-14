"""The file bench/decode.py writes with `--out`."""

from typing import TypedDict

from pydantic import TypeAdapter


class Decode(TypedDict):
    batch: int
    kind: str
    mode: str
    mean_ms: float
    p50_ms: float
    p99_ms: float
    tok_s_total: float
    tokens: list[list[int]]  # per step, per row


DECODE = TypeAdapter(list[Decode])

"""A tape on disk: `events.jsonl` with one op per line, and the values of its tensors in chunks.

tape/
  events.jsonl      one Event per line, without values
  values-00000.pt   {"<index>/<role>": [chip0, chip1]} for 256 events
  summary.json      written when the run ends
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, override

import torch

from tt_tape.compare import Diff
from tt_tape.tap import Event, Tensor

if TYPE_CHECKING:
    from pathlib import Path

CHUNK = 256


class Writer:
    """Write events as they come."""

    def __init__(self, folder: Path, meta: dict[str, Any] | None = None) -> None:
        """Start a tape in an empty folder."""
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.lines = (folder / "events.jsonl").open("w")
        self.values: dict[str, list[torch.Tensor]] = {}
        self.chunk = 0
        self.started = time.time()
        self.bytes = 0
        (folder / "meta.json").write_text(json.dumps(meta or {}, indent=1) + "\n")

    def add(self, event: Event) -> None:
        """Keep an event."""
        line = {
            k: v
            for k, v in vars(event).items()
            if k not in {"inputs", "outputs", "diff"}
        }
        line["inputs"] = [t.meta() for t in event.inputs]
        line["outputs"] = [t.meta() for t in event.outputs]
        if event.diff:
            line["diff"] = [asdict(d) for d in event.diff]
        self.lines.write(json.dumps(line) + "\n")
        for t in (*event.inputs, *event.outputs):
            if t.same:
                pass
            elif t.patch is not None:
                self.values[f"{event.index}/{t.role}"] = t.patch
            elif t.value is not None:
                self.values[f"{event.index}/{t.role}"] = t.value
            t.value = t.patch = None  # the recorder needs no more of them
        if event.index // CHUNK != self.chunk:
            self._flush()
            self.chunk = event.index // CHUNK

    def _flush(self) -> None:
        if self.values:
            file = self.folder / f"values-{self.chunk:05d}.pt"
            torch.save(self.values, file)
            self.bytes += file.stat().st_size
            self.values = {}

    def close(self, summary: dict[str, Any]) -> None:
        """Write what is left."""
        self._flush()
        self.lines.close()
        summary |= {
            "seconds": round(time.time() - self.started, 2),
            "bytes": self.bytes,
        }
        (self.folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


class Tape:
    """A tape to read. Values load per chunk when an op needs them."""

    def __init__(self, folder: Path) -> None:
        """Read the events."""
        self.folder = folder
        self.meta = json.loads((folder / "meta.json").read_text())
        summary = folder / "summary.json"
        self.summary = json.loads(summary.read_text()) if summary.exists() else {}
        self.events: list[Event] = []
        self._by_key: dict[tuple[str, int], Event] = {}
        self._chunks: dict[int, dict[str, list[torch.Tensor]]] = {}
        self._meta: dict[
            str, dict[str, Any]
        ] = {}  # tensors with a patch, by "<event>/<role>"
        self._resolved: dict[str, list[torch.Tensor]] = {}
        with (folder / "events.jsonl").open() as lines:
            for line in lines:
                self._add(json.loads(line))

    def _add(self, data: dict[str, Any]) -> None:
        for t in (*data["inputs"], *data["outputs"]):
            if t.get("delta"):
                self._meta[f"{data['index']}/{t['role']}"] = t
        inputs = [self._tensor(data["index"], t) for t in data.pop("inputs")]
        outputs = [self._tensor(data["index"], t) for t in data.pop("outputs")]
        diff = [Diff(**d) for d in data.pop("diff", [])]
        event = Event(**data, inputs=inputs, outputs=outputs, diff=diff)
        self.events.append(event)
        self._by_key[event.key, event.occurrence] = event

    def _tensor(self, index: int, data: dict[str, Any]) -> Tensor:
        fields = {k: v for k, v in data.items() if k != "kept"}
        if not data["kept"]:
            return Tensor(**fields)
        event, role = index, data["role"]
        if data.get("same"):
            event, role = _split(data["same"])
        return _Lazy(self, event, role, **fields)

    def value(self, event: int, role: str) -> list[torch.Tensor] | None:
        """The value of a tensor, with patches applied."""
        key = f"{event}/{role}"
        if key in self._resolved:
            return self._resolved[key]
        line = self._meta.get(key, {})
        stored = self.chunk(event).get(key)
        if stored is None or not line.get("delta"):
            return stored
        base = self.value(*_split(line["delta"]))
        if base is None:
            return None
        out = []
        for chip, x in enumerate(base):
            y = x.clone().flatten()
            y[stored[2 * chip]] = stored[2 * chip + 1]
            out.append(y.view(x.shape))
        self._resolved[key] = out
        while len(self._resolved) > 4:
            self._resolved.pop(next(iter(self._resolved)))
        return out

    def find(self, key: str, occurrence: int) -> Event | None:
        """The op with this key and occurrence."""
        return self._by_key.get((key, occurrence))

    def chunk(self, index: int) -> dict[str, list[torch.Tensor]]:
        """The values of the chunk of an event."""
        number = index // CHUNK
        if number not in self._chunks:
            file = self.folder / f"values-{number:05d}.pt"
            self._chunks[number] = torch.load(file) if file.exists() else {}
        return self._chunks[number]


def _split(ref: str) -> tuple[int, str]:
    event, _, role = ref.partition("/")
    return int(event), role


class _Lazy(Tensor):
    """A tensor whose value stays on disk until it is needed."""

    def __init__(self, tape: Tape, event: int, source: str, **fields: Any) -> None:
        super().__init__(**fields)
        self._tape, self._event, self._role = tape, event, source

    @property  # type: ignore[override]
    @override
    def value(self) -> list[torch.Tensor] | None:
        return self._tape.value(self._event, self._role)

    @value.setter
    def value(self, _: Any) -> None:
        pass

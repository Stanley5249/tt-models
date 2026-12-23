"""The sequences that Qwen4 runs at once, with their recurrent states on the device.

`Lanes.snapshot` copies the recurrent state of a lane into buffers that `Lanes.allocate_snapshots`
allocates, and `Lanes.restore` brings it back into a lane whose attention caches hold the
snapshot's tokens.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import ttnn

from tt_models.common.device import TILE
from tt_models.models.qwen4.ops.gdn import GdnCache

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tt_models.common import speculation as sampling
    from tt_models.models.qwen4.drafter import Drafter
    from tt_models.models.qwen4.layers import DecoderLayer


def dram_free(mesh: ttnn.MeshDevice) -> int:
    """The free DRAM per chip, in blocks of the largest free size."""
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return view.largest_contiguous_bytes_free_per_bank * view.num_banks


@dataclass
class Lane:
    """The sequence of a lane: its committed tokens and where its state stands."""

    table: list[int]  # the cache block of every block of positions
    tokens: array[int] = field(default_factory=lambda: array("i"))
    keep: int = 0  # rows of its last target step that continue, not folded in yet
    last_rows: int = 0  # the rows per lane of that step
    ple_where: int = TILE  # the PLE state row of that step's first row (`keep_matrix`)
    # its last drafts with their proposals (`sampling.draw`), for the next verification
    proposals: list[tuple[int, sampling.Proposal | None]] = field(default_factory=list)

    @property
    def position(self) -> int:
        return len(self.tokens)

    def accept(self, tokens: list[int], keep: int, rows: int):
        """Account for a target step of `tokens`, of `rows` rows per lane, of which the
        first `keep` continue the sequence."""
        self.tokens.extend(tokens[:keep])
        self.keep, self.last_rows, self.ple_where = keep, rows, TILE

    def rewind(self):
        """Uncommit the last target step's tokens: the lane's GDN and PLE states are not folded
        in yet, so a prefill pass can run them again from the state before the step."""
        del self.tokens[self.position - self.keep :]
        self.keep = self.last_rows = 0
        self.ple_where = TILE


@dataclass
class Snapshot:
    """A sequence state saved in a device slot or in host memory: see `Lanes.snapshot`."""

    slot: int | None  # None: in `host`
    tokens: array[int]
    keep: int
    last_rows: int
    ple_where: int
    host: list[ttnn.Tensor] | None = None


class Lanes:
    """Every lane's sequence, its GDN and PLE states, and the snapshots of them."""

    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        layers: Sequence[DecoderLayer],
        drafter: Drafter | None,
        count: int,
    ):
        self.mesh = mesh
        self.drafter = drafter
        self.states = [[layer.new_state() for layer in layers] for _ in range(count)]
        self.lanes = [Lane(table=[]) for _ in range(count)]
        # snapshot buffers, see `allocate_snapshots`
        self.saved: list[list[ttnn.Tensor]] = []
        self.host_buffers: list[list[ttnn.Tensor]] = []  # see `release`

    def __len__(self) -> int:
        return len(self.lanes)

    def __getitem__(self, lane: int) -> Lane:
        return self.lanes[lane]

    def _recurrent(self, lane: int) -> list[ttnn.Tensor]:
        """A lane's state besides the attention caches: GDN and PLE histories."""
        out: list[ttnn.Tensor] = []
        for state in self.states[lane]:
            for t in state:
                out += vars(t).values() if isinstance(t, GdnCache) else [t]
        if self.drafter is not None:
            out.append(self.drafter.rings[lane])
        return out

    def reset(self, lane: int):
        """Start a new sequence in a lane: zero its recurrent states in place, so that the traces
        keep their addresses. The attention caches need no zeros: steps read only the positions
        before them."""
        for t in self._recurrent(lane):
            ttnn.multiply(t, 0.0, output_tensor=t)
        self.lanes[lane] = Lane(table=self[lane].table)

    def allocate_snapshots(self, count: int, spare: int):
        """Allocate up to `count` snapshot buffers that leave more than `spare` bytes of DRAM
        free per chip."""
        while len(self.saved) < count:
            buffers = [ttnn.clone(t) for t in self._recurrent(0)]
            if dram_free(self.mesh) <= spare:
                for t in buffers:
                    t.deallocate(True)
                return
            self.saved.append(buffers)

    def snapshot(self, slot: int | None, lane: int) -> Snapshot:
        """Copy the sequence state of a lane into the buffers of `slot`, or into host memory if
        `slot` is None."""
        host = None
        if slot is None:
            # the read waits in the command queue behind the work before it, not on the host;
            # `restore` waits for it
            if self.host_buffers:
                host = self.host_buffers.pop()
                for src, dst in zip(self._recurrent(lane), host, strict=True):
                    ttnn.copy_device_to_host_tensor(src, dst, blocking=False)
            else:
                host = [
                    ttnn.from_device(t, blocking=False) for t in self._recurrent(lane)
                ]
        else:
            for src, dst in zip(self._recurrent(lane), self.saved[slot], strict=True):
                ttnn.copy(src, dst)
        s = self[lane]
        return Snapshot(slot, s.tokens[:], s.keep, s.last_rows, s.ple_where, host)

    def release(self, snap: Snapshot):
        """Keep the host buffers of a snapshot that is no longer used for the next one: a fresh
        112 MB costs about 35 ms of page faults."""
        if snap.host is not None:
            self.host_buffers.append(snap.host)
            snap.host = None

    def restore(self, snap: Snapshot, lane: int):
        """Continue the sequence of `snap` in a lane, whose attention caches must hold its tokens."""
        if snap.host is not None:
            ttnn.synchronize_device(self.mesh)  # the host copy is complete
            for src, dst in zip(snap.host, self._recurrent(lane), strict=True):
                ttnn.copy_host_to_device_tensor(src, dst)
        else:
            assert snap.slot is not None
            for src, dst in zip(
                self.saved[snap.slot], self._recurrent(lane), strict=True
            ):
                ttnn.copy(src, dst)
        s = self[lane]
        s.tokens = snap.tokens[:]
        s.keep, s.last_rows, s.ple_where = snap.keep, snap.last_rows, snap.ple_where
        s.proposals = []

    def move(self, src: int, dst: int):
        """Continue the sequence of lane `src` in lane `dst`; `src` keeps a copy."""
        for a, b in zip(self._recurrent(src), self._recurrent(dst), strict=True):
            ttnn.copy(a, b)
        s = self[src]
        self.lanes[dst] = replace(
            s, table=list(s.table), tokens=s.tokens[:], proposals=list(s.proposals)
        )

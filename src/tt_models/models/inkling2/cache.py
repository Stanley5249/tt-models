"""The paged keys and values of all visits, in the layout of vLLM's hybrid KV cache.

vLLM hands out blocks of 64 positions. It pages the 40 visits of local layers as five groups of eight and the
8 visits of global layers as one more, and each group has a page table of its own. A block belongs to one group at a
time, so the i-th visits of all groups share a pair of buffers. A local group frees the blocks that left the window.
"""

import torch
import ttnn

from tt_models.common.kv_groups import kv_groups
from tt_models.models.inkling2.config import Config
from tt_models.models.inkling2.ops.attend import BLOCK, DRAM, KV, Cache
from tt_models.models.inkling2.ops.parts import TILE

BLOCK_BYTES = (
    2 * BLOCK * 1088 // (TILE * TILE)
)  # of one channel of keys and values: BFP8 tiles hold 1088 bytes


class KvPool:
    """The buffers and the page tables that a pass reads."""

    def __init__(
        self, mesh: ttnn.MeshDevice, cfg: Config, lanes: int, tokens: int, blocks: int
    ) -> None:
        """Reserve `blocks` blocks for `lanes` sequences of at most `tokens` positions."""
        self.mesh, self.lanes, self.blocks = mesh, lanes, blocks
        self.width = (
            -(-tokens // BLOCK) + 1
        )  # the rows of a step may end past the limit
        self.locals = [cfg.is_local(v.layer) for v in cfg.visits]
        self.group_of = kv_groups(["local" if x else "global" for x in self.locals])
        self.groups = max(self.group_of) + 1
        heads = cfg.num_key_value_heads // mesh.get_num_devices()
        shape = ttnn.Shape([blocks, heads, BLOCK, cfg.head_dim])
        counts = [self.group_of.count(g) for g in range(self.groups)]
        assert len(set(counts)) == 1, "every group uses every buffer"
        buffers = [
            [
                ttnn.allocate_tensor_on_device(shape, KV, ttnn.TILE_LAYOUT, mesh, DRAM)
                for _ in range(2)
            ]
            for _ in range(counts[0])
        ]
        seen = [0] * self.groups
        self.visits: list[Cache] = []
        for group, local in zip(self.group_of, self.locals, strict=True):
            k, v = buffers[seen[group]]
            seen[group] += 1
            self.visits.append(Cache(k, v, group, local))
        self.host = torch.zeros(self.groups, lanes, self.width, dtype=torch.int32)
        self.tables = self._upload(device=True)

    def _upload(self, *, device: bool) -> ttnn.Tensor:
        return ttnn.from_torch(
            self.host.view(1, 1, self.groups * self.lanes, self.width),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh if device else None,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=DRAM if device else None,
        )

    def set(self, lane: int, table: torch.Tensor) -> None:
        """Give a lane its blocks [groups, n]. Entry 0 stands for a block that is not needed."""
        n = table.shape[1]
        self.host[:, lane, :n] = table
        self.host[:, lane, n:] = 0

    def flush(self) -> None:
        """Send the tables, if they changed."""
        ttnn.copy_host_to_device_tensor(self._upload(device=False), self.tables)

    @staticmethod
    def needed(cfg: Config, lanes: int, tokens: int, window: int) -> int:
        """Blocks for `assign`, with block 0 to spare."""
        locals_ = [cfg.is_local(v.layer) for v in cfg.visits]
        groups = kv_groups(["local" if x else "global" for x in locals_])
        total = 0
        for g in range(max(groups) + 1):
            local = locals_[groups.index(g)]
            total += -(-(min(tokens, window) if local else tokens) // BLOCK) + 1
        return 1 + lanes * total

    def assign(self, tokens: int, window: int) -> None:
        """Split the pool evenly between the lanes, for scripts that run without vLLM.

        Local groups reuse blocks after `window` positions, which must cover the attention's and a pass.
        """
        free = 1
        for g in range(self.groups):
            local = self.locals[self.group_of.index(g)]
            own = -(-(min(tokens, window) if local else tokens) // BLOCK) + 1
            for lane in range(self.lanes):
                blocks = torch.arange(free, free + own, dtype=torch.int32)
                self.host[g, lane] = blocks[torch.arange(self.width) % own]
                free += own
        if free > self.blocks:
            raise ValueError(f"{free} blocks needed, {self.blocks} reserved")
        self.flush()

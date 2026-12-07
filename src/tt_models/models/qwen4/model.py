"""Qwen4 decode on the device: one sequence, steps of 1 to 8 tokens.

A step embeds its tokens, repeats them over the residual streams and runs the 40 decoder layers.
Each layer mixes the streams into the block input (`HyperMix`), runs the GDN or QSA block, mixes
again with the block output injected, and runs the MoE block, whose output the next mix injects.
The final mixer feeds the LM head. The residual streams stay replicated on both chips; the blocks
split their heads and experts over the chips and exchange partial sums.

Layer 1 also adds the PLE block's n-gram features, which the host gathers for the step's tokens.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import ttnn
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from tt_models.models.gemma4.common import WeightLoader
from tt_models.models.gemma4.ops.dram_linear import linear_blocks
from tt_models.models.gemma4.ops.lm_head import LmHead
from tt_models.models.gemma4.ops.norm import gamma_tile_row
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.gemma4.ops.start import start_step
from tt_models.models.qwen4.attention import Attention, AttentionOps, rope_tables
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.linear_attention import LinearAttention, LinearAttentionOps
from tt_models.models.qwen4.moe import Moe, MoeOps
from tt_models.models.qwen4.ops.gdn import GdnCache
from tt_models.models.qwen4.ops.hyper import HyperMix, HyperWeights
from tt_models.models.qwen4.ple import HostPLE
from tt_models.models.qwen4.ple_block import PleBlock

PREFIX = "model.language_model."
MAX_ROWS = 8  # tokens per step


@dataclass
class Step:
    """The device inputs of a step of R tokens of the sequence."""

    tokens: ttnn.Tensor  # uint32 [1, R]
    cur_pos: ttnn.Tensor  # int32 [R]
    rope: tuple  # (cos table, sin table, uint32 [1, R] rows)
    page_table: ttnn.Tensor  # int32 [R, width], the same row for every token
    update_pos: (
        list[ttnn.Tensor] | None
    )  # one int32 [R] per row with only that row active
    meta: ttnn.Tensor  # GDN: how much of the last step continues
    ple: ttnn.Tensor  # [1, 1, 32, E] n-gram embedding rows


class DecoderLayer:
    def __init__(self, loader, weights: Weights, cfg, idx: int, ops: "Ops"):
        self.ops = ops
        self.linear = cfg.layer_types[idx] == "linear_attention"
        p = f"{PREFIX}layers.{idx}."
        self.attn_hyper = ops.upload_hyper(weights, p + "attn_hyper_connection.")
        self.mlp_hyper = ops.upload_hyper(weights, p + "mlp_hyper_connection.")
        self.linear_attn = self.self_attn = None
        if self.linear:
            self.linear_attn = LinearAttention(loader, weights, idx, ops.linear)
        else:
            self.self_attn = Attention(loader, weights, cfg, idx, ops.attention)
        self.moe = Moe(loader, weights, cfg, idx, ops.moe)
        has_ple = idx + 1 in (cfg.ple_layer_ids or [])
        self.ple = PleBlock(loader, weights, cfg, idx) if has_ple else None

    def decode(self, x, y, w, step: Step, state):
        """x: the residual streams, y and w: the last MoE output and its injection weights (or None).
        state: the layer's GdnCache, or its (k cache, v cache), and the PLE history if any."""
        hyper = self.ops.hyper
        if self.ple is not None:
            if y is not None:  # inject y first: the PLE gates on the whole residual
                mixed, x2, _ = hyper(x, self.attn_hyper, y, w)
                mixed.deallocate(True)
                _free(x, y, w)
                x, y, w = x2, None, None
            x2 = self.ple(x, step.ple, state[-1])
            x.deallocate(True)
            x = x2
        mixed, x2, w1 = hyper(x, self.attn_hyper, y, w)
        if x2 is not x:
            _free(x, y, w)
        if self.linear_attn is not None:
            out = self.linear_attn.decode(mixed, state[0], step.meta)
        else:
            assert self.self_attn is not None
            k_cache, v_cache = state[0]
            out = self.self_attn.decode(
                mixed,
                step.rope,
                k_cache,
                v_cache,
                step.page_table,
                step.cur_pos,
                step.update_pos,
            )
        mixed.deallocate(True)
        mixed, x3, w2 = hyper(x2, self.mlp_hyper, out, w1)
        _free(x2, out, w1)
        y = self.moe.decode(mixed, step.cur_pos)
        mixed.deallocate(True)
        return x3, y, w2


def _free(*tensors):
    for t in tensors:
        if t is not None:
            t.deallocate(True)


class Ops:
    """The programs shared by the layers."""

    def __init__(self, place: Placement, cfg):
        self.place = place
        self.hyper = HyperMix(
            place, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank, cfg.rms_norm_eps
        )
        self.linear = LinearAttentionOps(place, cfg)
        self.attention = AttentionOps(place, cfg)
        self.moe = MoeOps(place, cfg)

    def upload_hyper(self, weights: Weights, p: str) -> HyperWeights:
        def get(name):
            return weights.tensor(p + name).float()

        inject = None
        if p + "block_inject_weight.weight" in weights.files:
            inject = get("block_inject_weight.weight")
        return self.hyper.upload(
            self.place.mesh,
            get("hc_norm.weight"),
            get("input_mix_weight_down.weight"),
            get("input_mix_weight_up.weight"),
            inject,
        )


class Qwen4TT:
    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        snapshot: Path,
        cache_dir: Path,
        max_seq_len: int = 4096,
        block_size: int = 64,
        num_layers: int | None = None,
    ):
        self.mesh = mesh
        raw = json.loads((snapshot / "config.json").read_bytes())["text_config"]
        self.cfg = cfg = Qwen4ExpTextConfig.from_dict(raw)
        self.weights = weights = Weights(snapshot)
        self.tp = mesh.get_num_devices()
        self.hidden = H = cfg.hidden_size
        self.vocab = cfg.vocab_size
        self.streams = cfg.hc_count
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        loader = WeightLoader(mesh, cache_dir)
        self.place = place = Placement(mesh)
        self.ops = ops = Ops(place, cfg)
        self.num_layers = num_layers or cfg.num_hidden_layers
        self.layers = [
            DecoderLayer(loader, weights, cfg, i, ops) for i in range(self.num_layers)
        ]
        self.final_hyper = ops.upload_hyper(weights, PREFIX + "hyper_connection_mixer.")
        self.lm_head = LmHead(place, H, self.vocab // self.tp, ttnn.bfloat8_b)
        self.lm_head_weight = loader.put(
            "lm_head",
            lambda: linear_blocks(
                list(weights.tensor("lm_head.weight").T.chunk(self.tp, dim=-1)),
                self.lm_head.cols,
            ),
            ttnn.bfloat8_b,
            shard_dim=0,
            memory_config=self.lm_head.memory_config(),
        )
        self.embed_table = loader.put(
            "embed_table_split",
            lambda: weights.tensor(PREFIX + "embed_tokens.weight")[None, None],
            shard_dim=-1,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        self.ones = loader.put("ones_row", lambda: gamma_tile_row(torch.ones(H)))
        self.rope_tables = [
            self._replicated(t.reshape(1, 1, max_seq_len, -1), ttnn.ROW_MAJOR_LAYOUT)
            for t in rope_tables(cfg, max_seq_len)
        ]
        self.ple_table = HostPLE(snapshot)
        self.logits = {}  # buffers by rows
        self._new_state()

    # -- state ---------------------------------------------------------------

    def _replicated(self, t, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16):
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _new_state(self):
        ops = self.ops
        blocks = -(-self.max_seq_len // self.block_size)
        self.states = []
        for layer in self.layers:
            if layer.linear_attn is not None:
                state = [layer.linear_attn.cache()]
            else:
                shape = (blocks, ops.attention.n_kv, self.block_size, ops.attention.dim)
                state = [
                    tuple(
                        ttnn.zeros(
                            shape,
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            device=self.mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        for _ in range(2)
                    )
                ]
            if layer.ple is not None:
                state.append(layer.ple.history())
            self.states.append(state)
        self.table_width = blocks
        self.position = 0
        self.last_rows = 0  # tokens of the last step, all accepted
        self.history = None  # the last two tokens, for the n-gram hash

    def reset(self):
        """Start a new sequence with new, zeroed states and caches."""
        for state in self.states:
            for t in state:
                _free(
                    *(
                        t
                        if isinstance(t, tuple)
                        else vars(t).values()
                        if isinstance(t, GdnCache)
                        else (t,)
                    )
                )
        self._new_state()

    # -- step ----------------------------------------------------------------

    def _ints(self, values, dtype=ttnn.int32, shape=None):
        t = torch.tensor(values, dtype=torch.int32)
        if shape is not None:
            t = t.reshape(shape)
        return self._replicated(t, ttnn.ROW_MAJOR_LAYOUT, dtype)

    def make_step(self, tokens: list[int]) -> Step:
        """Device inputs of the next step, which continues the sequence with `tokens`."""
        rows = len(tokens)
        assert 1 <= rows <= MAX_ROWS
        pos = list(range(self.position, self.position + rows))
        assert pos[-1] < self.max_seq_len
        ids = torch.tensor(tokens)[None]
        e = torch.zeros(1, 1, 32, int(self.cfg.ple_embed_dim or 0))
        e[0, 0, :rows] = self.ple_table.lookup(ids, self.history)[0].float()
        update = None
        if rows > 1:
            update = [
                self._ints([p if r == q else -1 for q, p in enumerate(pos)])
                for r in range(rows)
            ]
        gdn = self.ops.linear.gdn
        return Step(
            tokens=self._ints(tokens, ttnn.uint32, (1, rows)),
            cur_pos=self._ints(pos),
            rope=(*self.rope_tables, self._ints(pos, ttnn.uint32, (1, rows))),
            page_table=self._ints([list(range(self.table_width))] * rows),
            update_pos=update,
            meta=gdn.meta(self.last_rows, max(self.last_rows, 1)),
            ple=self._replicated(e, ttnn.TILE_LAYOUT),
        )

    def advance(self, tokens: list[int]):
        """Account for a step whose tokens all continue the sequence."""
        history = ([] if self.history is None else self.history[0].tolist()) + tokens
        if self.history is None:
            history = [self.cfg.eos_token_id] * 2 + history
        self.history = torch.tensor(history[-2:])[None]
        self.position += len(tokens)
        self.last_rows = len(tokens)

    def forward(self, step: Step, rows: int, logits: bool = True):
        """The device graph of a step. Returns the logits buffer or the (value, token) pairs."""
        place, hyper = self.place, self.ops.hyper
        emb, normed = start_step(
            place, step.tokens, self.embed_table, self.ones, self.cfg.rms_norm_eps
        )
        normed.deallocate(True)
        x = ttnn.concat(
            [emb] * self.streams, dim=2, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        emb.deallocate(True)
        y = w = None
        for layer, state in zip(self.layers, self.states):
            x, y, w = layer.decode(x, y, w, step, state)
        mixed, _, _ = hyper(x, self.final_hyper, y, w)
        _free(x, y, w)
        buffer = None
        if logits:
            if rows not in self.logits:
                self.logits[rows] = self.lm_head.allocate_logits(rows)
            buffer = self.logits[rows]
        best = self.lm_head(mixed, self.lm_head_weight, buffer)
        mixed.deallocate(True)
        return buffer if logits else best

    def step(self, tokens: list[int]) -> torch.Tensor:
        """Run the next `tokens` of the sequence; returns their float logits [R, V]."""
        step = self.make_step(tokens)
        out = self.forward(step, len(tokens))
        self.advance(tokens)
        host = ttnn.to_torch(
            out, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1)
        )
        return host.reshape(len(tokens), -1).float()

"""Qwen4 decode on the device: one sequence, steps of 1 to 8 tokens, with MTP drafts.

The host looks up the step's token embeddings and n-gram rows, so a step starts from the
embeddings repeated over the residual streams and runs the 40 decoder layers. Each layer mixes the
streams into the block input (`HyperMix`), runs the GDN or QSA block, mixes again with the block
output injected, and runs the MoE block, whose output the next mix injects. The final mixer feeds
the LM head. The residual streams stay replicated on both chips; the blocks split their heads and
experts over the chips and exchange partial sums. Layer 1 also adds the PLE block's n-gram features.

The MTP layer (`Drafter`) drafts the token after the next from the target's residual streams and the
next token. A target step verifies the last token and a draft as two rows; the next step keeps the
draft's row of the recurrent states only if the draft was right (see `Step.keep`).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import ttnn
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from tt_models.models.gemma4.common import HIFI3, TILE, WeightLoader
from tt_models.models.gemma4.ops.dram_linear import linear_blocks
from tt_models.models.gemma4.ops.lm_head import LmHead
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.qwen4.attention import Attention, AttentionOps, rope_tables
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.linear_attention import LinearAttention, LinearAttentionOps
from tt_models.models.qwen4.moe import Moe, MoeOps
from tt_models.models.qwen4.ops.gdn import GdnCache
from tt_models.models.qwen4.ops.hyper import HyperMix, HyperWeights, to_row_tiles
from tt_models.models.qwen4.ple import HostPLE
from tt_models.models.qwen4.ple_block import PleBlock, from_streams, to_streams

PREFIX = "model.language_model."
STEP_ROWS = (1, 2, 4, 8)  # tokens per step: the tile heights


@dataclass
class Step:
    """The device inputs of a step of R consecutive tokens of the sequence."""

    x: ttnn.Tensor  # the token embeddings, repeated over the streams, as `row_tiles`
    embed: ttnn.Tensor  # the token embeddings as [1, 1, 32, H] tiles (for the drafter)
    cur_pos: ttnn.Tensor  # int32 [R]
    rope: tuple  # (cos table, sin table, uint32 [1, R] rows)
    page_table: ttnn.Tensor  # int32 [R, width], the same row for every token
    update_pos: list[ttnn.Tensor] | None  # per row: int32 [R], only that row active
    meta: ttnn.Tensor  # GDN: how much of the last step continues
    ple: ttnn.Tensor  # [1, 1, 32, E] n-gram embedding rows
    keep: int  # rows of the last step that continue the sequence
    rows: int


def _free(*tensors):
    for t in tensors:
        if t is not None:
            t.deallocate(True)


class DecoderLayer:
    def __init__(
        self,
        loader,
        weights: Weights,
        cfg,
        layer: str,
        key: str,
        linear: bool,
        ple: bool,
        ops: "Ops",
    ):
        """layer: the checkpoint prefix of the layer; key: its prefix in the weight cache."""
        self.ops = ops
        self.attn_hyper = ops.upload_hyper(weights, layer + "attn_hyper_connection.")
        self.mlp_hyper = ops.upload_hyper(weights, layer + "mlp_hyper_connection.")
        self.linear_attn = self.self_attn = None
        if linear:
            self.linear_attn = LinearAttention(loader, weights, layer, key, ops.linear)
        else:
            self.self_attn = Attention(loader, weights, cfg, layer, key, ops.attention)
        self.moe = Moe(loader, weights, cfg, layer, key, ops.moe)
        self.ple = PleBlock(loader, weights, cfg, layer, key) if ple else None

    def new_state(self, mesh, blocks: int, block_size: int) -> list:
        """The GdnCache, or the (k, v) caches; then the PLE state if any."""
        if self.linear_attn is not None:
            state = [self.linear_attn.cache()]
        else:
            ops = self.ops.attention
            shape = (blocks, ops.n_kv, block_size, ops.dim)
            state = [
                tuple(
                    ttnn.zeros(
                        shape,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    for _ in range(2)
                )
            ]
        if self.ple is not None:
            state.append(self.ple.history())
        return state

    def decode(self, x, y, w, step: Step, state):
        """x: the residual streams, y and w: the last MoE output and its injection weights (or None).
        Returns the next (x, y, w); frees the inputs."""
        hyper = self.ops.hyper
        if self.ple is not None:
            if y is not None:  # inject y first: the PLE gates on the whole residual
                mixed, x2, _ = hyper(x, self.attn_hyper, y, w)
                mixed.deallocate(True)
                _free(x, y, w)
                x, y, w = x2, None, None
            x2 = self.ple(x, step.ple, state[-1], step.keep)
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


class Drafter:
    """The MTP layer: from the target's residual streams at position p and the embedding of the
    token at p + 1, the block input of a decoder layer of its own, whose final mix the shared LM
    head turns into the draft of the token at p + 2.

        x_s = fc_hidden(norm_hidden(streams)_s) + fc_embedding(norm_embedding(embedding))
    """

    def __init__(self, loader, weights: Weights, cfg, ops: Ops):
        self.ops = ops
        self.mesh = loader.mesh
        self.streams, self.hidden = cfg.hc_count, cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        S, H = self.streams, self.hidden
        self.layer = DecoderLayer(
            loader, weights, cfg, "mtp.layers.0.", "MTP", False, False, ops
        )
        self.final_hyper = ops.upload_hyper(weights, "mtp.hyper_connection_mixer.")

        def get(name):
            return weights.tensor("mtp." + name)

        def linear(name):
            return loader.put(
                f"MTP.{name}", lambda: get(name + ".weight").T, ttnn.bfloat8_b
            )

        self.fc_hidden, self.fc_embedding = linear("fc_hidden"), linear("fc_embedding")

        def gamma(name, shape):
            return loader.put(
                f"MTP.{name}",
                lambda: (1.0 + get(name + ".weight").float()).reshape(shape),
            )

        self.g_hidden = gamma("pre_fc_norm_hidden", (1, S, 1, H))
        self.g_embedding = gamma("pre_fc_norm_embedding", (1, 1, 1, H))

    def forward(self, streams, step: Step, state, keep_rows: int):
        """streams: the target's residual `row_tiles` of R rows, of which the first `keep_rows`
        continue; step: the drafter's step of those rows, with the next tokens' embeddings.
        Returns the final mix `row_tiles` for the LM head."""
        S, H = self.streams, self.hidden
        hs = to_streams(streams, S, H, streams.shape[3] // TILE)
        sq = ttnn.sum(ttnn.multiply(hs, hs), dim=-1, keepdim=True)
        inv = ttnn.rsqrt(
            ttnn.add(
                ttnn.multiply(ttnn.sum(sq, dim=1, keepdim=True), 1 / (S * H)), self.eps
            )
        )
        hn = ttnn.multiply(ttnn.multiply(hs, inv), self.g_hidden)
        branch = ttnn.matmul(hn, self.fc_hidden, compute_kernel_config=HIFI3)
        en = ttnn.multiply(
            ttnn.rms_norm(step.embed, epsilon=self.eps), self.g_embedding
        )
        emb = ttnn.matmul(en, self.fc_embedding, compute_kernel_config=HIFI3)
        x = from_streams(ttnn.add(branch, emb), S, H, keep_rows)
        x, y, w = self.layer.decode(x, None, None, step, state)
        mixed, streams, _ = self.ops.hyper(x, self.final_hyper, y, w)
        _free(x, y, w, streams)
        return mixed


class Qwen4TT:
    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        snapshot: Path,
        cache_dir: Path,
        max_seq_len: int = 4096,
        block_size: int = 64,
        num_layers: int | None = None,
        mtp: bool = True,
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
        ple = cfg.ple_layer_ids or []
        assert cfg.layer_types is not None
        self.layers = [
            DecoderLayer(
                loader,
                weights,
                cfg,
                f"{PREFIX}layers.{i}.",
                f"L{i}",
                cfg.layer_types[i] == "linear_attention",
                i + 1 in ple,
                ops,
            )
            for i in range(self.num_layers)
        ]
        self.final_hyper = ops.upload_hyper(weights, PREFIX + "hyper_connection_mixer.")
        self.drafter = Drafter(loader, weights, cfg, ops) if mtp else None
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
        self.embeddings = weights.tensor(PREFIX + "embed_tokens.weight")  # host, mapped
        self.rope_tables = [
            self._replicated(t.reshape(1, 1, max_seq_len, -1), ttnn.ROW_MAJOR_LAYOUT)
            for t in rope_tables(cfg, max_seq_len)
        ]
        self.ple_table = HostPLE(snapshot)
        self.logits = {}  # buffers by rows
        self.states = []
        self.draft_state = []
        self._new_state()

    # -- state ---------------------------------------------------------------

    def _replicated(
        self, t, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory=None
    ):
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=memory or ttnn.DRAM_MEMORY_CONFIG,
        )

    def _new_state(self):
        blocks = -(-self.max_seq_len // self.block_size)
        new = [
            layer.new_state(self.mesh, blocks, self.block_size) for layer in self.layers
        ]
        self.states = new
        if self.drafter is not None:
            self.draft_state = self.drafter.layer.new_state(
                self.mesh, blocks, self.block_size
            )
        self.table_width = blocks
        self.position = 0  # tokens of the sequence that the target has taken
        self.last_rows = 0  # rows of the last target step
        self.keep = 0  # of which continue the sequence
        self.ngram = None  # the last two tokens, for the n-gram hash

    def reset(self):
        """Start a new sequence with new, zeroed states and caches."""
        for state in self.states + [self.draft_state]:
            for t in state:
                if isinstance(t, GdnCache):
                    _free(*vars(t).values())
                elif isinstance(t, tuple):
                    _free(*t)
                else:
                    _free(t)
        self._new_state()

    # -- steps ---------------------------------------------------------------

    def _ints(self, values, dtype=ttnn.int32, shape=None):
        t = torch.tensor(values, dtype=torch.int32)
        if shape is not None:
            t = t.reshape(shape)
        return self._replicated(t, ttnn.ROW_MAJOR_LAYOUT, dtype)

    def make_step(self, tokens: list[int], first: int, ple: bool = True) -> Step:
        """Device inputs of a step of `tokens` at positions first, first + 1, ..."""
        rows = len(tokens)
        assert rows in STEP_ROWS
        pos = list(range(first, first + rows))
        assert pos[-1] < self.max_seq_len
        emb = self.embeddings[torch.tensor(tokens)].float()  # [R, H]
        e = torch.zeros(1, 1, TILE, self.cfg.ple_embed_dim or 0)
        if ple:
            e[0, 0, :rows] = self.ple_table.lookup(
                torch.tensor(tokens)[None], self.ngram
            )[0].float()
        update = None
        if rows > 1:
            update = [
                self._ints([p if r == q else -1 for q, p in enumerate(pos)])
                for r in range(rows)
            ]
        embed = torch.zeros(1, 1, TILE, self.hidden)
        embed[0, 0, :rows] = emb
        gdn = self.ops.linear.gdn
        return Step(
            x=self._replicated(
                to_row_tiles(emb.repeat(1, self.streams)).to(torch.bfloat16),
                memory=ttnn.L1_MEMORY_CONFIG,
            ),
            embed=self._replicated(embed, ttnn.TILE_LAYOUT),
            cur_pos=self._ints(pos),
            rope=(*self.rope_tables, self._ints(pos, ttnn.uint32, (1, rows))),
            page_table=self._ints([list(range(self.table_width))] * rows),
            update_pos=update,
            meta=gdn.meta(self.keep, max(self.last_rows, 1)),
            ple=self._replicated(e, ttnn.TILE_LAYOUT),
            keep=self.keep,
            rows=rows,
        )

    def forward(self, step: Step, logits: bool = False):
        """The target's device graph of a step. Returns (the residual streams before the final mix,
        the logits buffer or the best (value, token) pairs)."""
        hyper = self.ops.hyper
        # the layers free their inputs; the step's input stays for the next run of a trace
        x = ttnn.clone(step.x, memory_config=ttnn.L1_MEMORY_CONFIG)
        y = w = None
        for layer, state in zip(self.layers, self.states):
            x, y, w = layer.decode(x, y, w, step, state)
        mixed, streams, _ = hyper(x, self.final_hyper, y, w)
        _free(x, y, w)
        return streams, self._head(mixed, step.rows, logits)

    def _head(self, mixed, rows: int, logits: bool):
        buffer = None
        if logits:
            if rows not in self.logits:
                self.logits[rows] = self.lm_head.allocate_logits(rows)
            buffer = self.logits[rows]
        best = self.lm_head(mixed, self.lm_head_weight, buffer)
        mixed.deallocate(True)
        return buffer if logits else best

    def greedy(self, best, rows: int) -> list[int]:
        """The most likely token of every row from the best pairs of both chips."""
        pairs = ttnn.to_torch(
            best, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        )
        cells = pairs.reshape(self.tp, -1, 2)[:, :rows]
        scores = cells[..., 0].contiguous().view(torch.float32)
        winners = cells[..., 1].long()
        return winners.gather(0, scores.argmax(0, keepdim=True))[0].tolist()

    def host_logits(self, buffer, rows: int) -> torch.Tensor:
        out = ttnn.to_torch(
            buffer, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1)
        )
        return out.reshape(rows, -1).float()

    def accept(self, tokens: list[int], keep: int):
        """Account for a target step of `tokens` of which the first `keep` continue the sequence."""
        history = ([] if self.ngram is None else self.ngram[0].tolist()) + tokens[:keep]
        if self.ngram is None:
            history = [self.cfg.eos_token_id] * 2 + history
        self.ngram = torch.tensor(history[-2:])[None]
        self.position += keep
        self.last_rows = len(tokens)
        self.keep = keep

    def draft(self, streams, tokens: list[int], first: int) -> int:
        """Run the drafter on the first len(tokens) rows of the target `streams`, whose next tokens
        are `tokens` at positions first, ...; returns the draft of the last row."""
        assert self.drafter is not None
        step = self.make_step(tokens, first, ple=False)
        mixed = self.drafter.forward(streams, step, self.draft_state, len(tokens))
        best = self._head(mixed, len(tokens), False)
        return self.greedy(best, len(tokens))[-1]

    # -- generation ----------------------------------------------------------

    def step_logits(self, tokens: list[int]) -> torch.Tensor:
        """Teacher-forced: run the next `tokens` of the sequence; returns their logits [R, V]."""
        step = self.make_step(tokens, self.position)
        streams, buffer = self.forward(step, logits=True)
        streams.deallocate(True)
        self.accept(tokens, len(tokens))
        return self.host_logits(buffer, len(tokens))

    def generate(self, prompt: list[int], count: int, mtp: bool = True):
        """Greedy decode of `count` tokens after `prompt`. Returns (tokens, target steps)."""
        self.reset()
        mtp = mtp and self.drafter is not None
        out: list[int] = []
        steps = 0
        draft = None
        last = -1
        start = 0
        while start < len(prompt):
            size = next(r for r in STEP_ROWS[::-1] if r <= len(prompt) - start)
            chunk = prompt[start : start + size]
            step = self.make_step(chunk, start)
            streams, best = self.forward(step)
            last = self.greedy(best, len(chunk))[-1]
            self.accept(chunk, len(chunk))
            if mtp:
                nxt = prompt[start + 1 : start + len(chunk) + 1]
                nxt += [last] * (len(chunk) - len(nxt))
                draft = self.draft(streams, nxt, start)
            streams.deallocate(True)
            start += size
        token = last
        out.append(token)
        while len(out) < count:
            rows = [token] if draft is None else [token, draft]
            first = self.position
            step = self.make_step(rows, first)
            streams, best = self.forward(step)
            steps += 1
            got = self.greedy(best, len(rows))
            keep = 2 if draft is not None and got[0] == draft else 1
            self.accept(rows, keep)
            out += got[:keep]  # with a right draft, got[0] is the draft
            token = out[-1]
            if mtp:
                draft = self.draft(streams, rows[1:keep] + [token], first)
            streams.deallocate(True)
        return out[:count], steps

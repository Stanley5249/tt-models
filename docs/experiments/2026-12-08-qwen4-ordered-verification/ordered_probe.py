# ruff: noqa: INP001, T201 -- standalone device diagnostic
"""Run from the tt-models checkout at commit 98b80d."""

import json
from pathlib import Path

import torch
import ttnn
from tokenizers import Tokenizer

from tt_models.common.mesh import open_n300
from tt_models.models.qwen4.model import Qwen4TT
from tt_models.models.qwen4.ops.hyper import from_row_tiles, to_row_tiles

snapshot = next(
    (
        Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots"
    ).iterdir()
)
tok = Tokenizer.from_file(str(snapshot / "tokenizer-compat/tokenizer.json"))
c = json.loads(
    (
        Path(__file__).resolve().parent.parent
        / "2026-12-08-qwen4-traced-serving/parity.json"
    ).read_text()
)[0]
ids = (
    tok.encode(
        "<|im_start|>user\n" + c["prompt"] + "<|im_end|>\n<|im_start|>assistant\n"
    ).ids
    + c["one_draft_ids"]
)
stop = len(ids) - 29
with open_n300(400_000_000) as mesh:
    m = Qwen4TT(mesh, snapshot, Path("cache/qwen4-decode"), max_seq_len=2048, mtp=False)
    m.prepare()

    def prefix():
        m.reset()
        while m.position < stop:
            m.prefill_chunk(ids[:stop])

    def run(n):
        first = m.position
        step = m.steps[n]
        inp = ids[first : first + n]
        m.load_step(step, inp, first)
        x = ttnn.clone(step.x, memory_config=ttnn.L1_MEMORY_CONFIG)
        y = w = None
        obs = []
        for layer, state in zip(m.layers, m.states):
            x, y, w = layer.decode(x, y, w, step, state)

            def read(v):
                return from_row_tiles(
                    ttnn.to_torch(
                        v, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)
                    )[0],
                    n,
                ).float()

            obs.append((read(x), read(y)))
        m.accept(inp, n)
        return obs

    ops = m.layers[0].linear_attn.ops
    orig = ops.gdn
    one = orig.meta(1, 1)

    def read(t, n):
        return [
            from_row_tiles(ch, n)
            for ch in ttnn.to_torch(
                t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)
            )
        ]

    def write(parts):
        n, w = parts[0].shape
        dest = m.place.row_tiles(w // 32, n)
        host = ttnn.from_torch(
            torch.cat([to_row_tiles(part) for part in parts]),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        ttnn.copy_host_to_device_tensor(host, dest)
        return dest

    def ordered(proj, weights, cache, meta):
        n = proj.shape[-1] // 32
        if n == 1:
            return orig(proj, weights, cache, one)
        parts = read(proj, n)
        result = [[], []]
        for j in range(n):
            p = write([v[j : j + 1] for v in parts])
            v = orig(p, weights, cache, meta if j == 0 else one)
            for acc, chunk in zip(result, read(v, 1)):
                acc.append(chunk)
        return write([torch.cat(acc) for acc in result])

    prefix()
    ops.gdn = ordered
    grouped = run(4)
    after = run(1)
    ops.gdn = orig
    prefix()
    for j in range(5):
        serial = run(1)
        expected = after if j == 4 else grouped
        row = 0 if j == 4 else j
        for k, (ss, gg) in enumerate(zip(serial, expected)):
            diffs = [
                float((s.flatten() - g[row]).norm() / s.norm()) for s, g in zip(ss, gg)
            ]
            if any(diffs):
                print("FIRST", j, k, diffs, flush=True)
                break
        else:
            print("EXACT", j, flush=True)

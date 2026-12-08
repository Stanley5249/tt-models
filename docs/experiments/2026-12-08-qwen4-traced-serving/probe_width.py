#!/usr/bin/env python3
"""Compare target widths at the first divergent Python token."""

import json
import logging
from pathlib import Path

import ttnn
from tokenizers import Tokenizer

from tt_models.common.mesh import open_n300
from tt_models.models.qwen4.model import Qwen4TT
from tt_models.models.qwen4.ops.hyper import from_row_tiles

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("qwen4.width")
snapshot = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
)
tok = Tokenizer.from_file(str(snapshot / "tokenizer-compat/tokenizer.json"))
cases = json.loads(Path(__file__).with_name("parity.json").read_text())
with open_n300(400_000_000) as mesh:
    m = Qwen4TT(mesh, snapshot, Path("cache/qwen4-decode"), max_seq_len=2048, mtp=False)
    m.prepare(target=(1, 2, 4, 8))
    c = cases[0]
    ids = (
        tok.encode(
            "<|im_start|>user\n" + c["prompt"] + "<|im_end|>\n<|im_start|>assistant\n"
        ).ids
        + c["one_draft_ids"]
    )
    stop = len(ids) - 28 - 1

    def prefix():
        m.reset()
        while m.position < stop:
            n = max(s for s in m.steps if s + m.position <= stop)
            m.advance(ids[m.position : m.position + n], depth=0)

    def run(tokens):
        prefix()
        step = m.new_step(len(tokens))
        m.load_step(step, tokens, stop)
        x = ttnn.clone(step.x, memory_config=ttnn.L1_MEMORY_CONFIG)
        y = w = None
        layers = []
        for layer, state in zip(m.layers, m.states):
            x, y, w = layer.decode(x, y, w, step, state)

            def row(v):
                return from_row_tiles(
                    ttnn.to_torch(
                        v, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)
                    )[0],
                    len(tokens),
                )[0].float()

            layers.append((row(x), row(y)))
        mixed, _, _ = m.ops.hyper(x, m.final_hyper, y, w)
        buf = m._head(mixed, len(tokens), True)  # noqa: SLF001 - compare full eager logits
        return m.host_logits(buf, len(tokens))[0], layers

    results = []
    for n, tail in [
        (1, []),
        (2, ids[stop + 1 : stop + 2]),
        (4, ids[stop + 1 : stop + 4]),
        (4, [51, 27, 199]),
    ]:
        h, states = run([ids[stop]] + tail)
        log.info("window %d width %d tail %s top %s", stop, n, tail, h.topk(4))
        if results:
            base = results[0][1]
            log.info(
                "relative x,y per layer %s",
                [
                    (
                        round(float((x - a).norm() / a.norm()), 4),
                        round(float((y - b).norm() / b.norm()), 4),
                    )
                    for (x, y), (a, b) in zip(states, base)
                ],
            )
        if len(results) == 3:
            log.info(
                "changing future max logits delta %s",
                float((h - results[-1][0]).abs().max()),
            )
        results.append((h, states))

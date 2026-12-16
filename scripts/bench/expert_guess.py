"""Fit the guess of every layer's experts, for `Gemma4TT(expert_guess=...)`.

    pixi run python scripts/bench/expert_guess.py artifacts/expert_guess.pt

The router sees the residual stream after the attention. A guess uses the same weights on the stream
before it, plus a correction that least squares fits to the difference of the logits. Texts are Pi
sessions, guides and sources of this repository. Prints the share of the selected experts among the
eight guessed ones, on a session and on evaluation windows that the fit did not see.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any
from unittest import mock

import torch
import ttnn
from transformers import AutoTokenizer

from tt_models.common.mesh import open_n300
from tt_models.models.gemma4 import model as gemma4
from tt_models.models.gemma4.checkpoint import resolve_snapshot
from tt_models.models.gemma4.model import Gemma4TT
from tt_models.models.gemma4.moe import router_weight

SESSIONS = Path("scripts/serve/sessions")
WINDOW = 4096
RIDGE = 0.01  # of the mean square of an input
TOP_K = 8


def session(name: str) -> str:
    with gzip.open(SESSIONS / f"pi-{name}.jsonl.gz", "rt") as file:
        turns = [json.loads(line)["request"]["messages"] for line in file][-1]
    return "\n".join(
        f"<|turn>{t['role']}\n{t.get('content') or ''}{t.get('tool_calls') or ''}<turn|>"
        for t in turns
    )


def texts(paths: list[Path]) -> str:
    return "\n\n".join(p.read_text() for p in sorted(paths))


class Fit:
    """Collects the streams before and after the attention of every layer during prefill."""

    def __init__(self, model: Gemma4TT):
        self.weights = [
            router_weight(model.ckpt, layer.ff.prefix) for layer in model.layers
        ]
        hidden, experts = self.weights[0].shape
        layers = len(self.weights)
        self.square = torch.zeros(layers, hidden, hidden)
        self.cross = torch.zeros(layers, hidden, experts)
        self.shift = torch.zeros(layers, hidden, experts)
        self.hits = torch.zeros(2)  # without and with the fit
        self.seen = 0
        self.tokens = 0  # of the prefill pass
        self.training = True
        self.before = torch.empty(0)
        for i, layer in enumerate(model.layers):
            self._watch(i, layer)

    def _normed(self, x: ttnn.Tensor) -> torch.Tensor:
        rows = ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float()[0, 0, : self.tokens]
        return rows / (rows.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()

    def _watch(self, i: int, layer: gemma4.DecoderLayer):
        prefill, route = layer.prefill, layer.ff.route

        def watched_prefill(x: ttnn.Tensor, *args: Any):
            self.before = self._normed(x)
            return prefill(x, *args)

        def watched_route(residual: ttnn.Tensor):
            self._add(i, self.before, self._normed(residual) @ self.weights[i])
            return route(residual)

        mock.patch.object(layer, "prefill", watched_prefill).start()
        mock.patch.object(layer.ff, "route", watched_route).start()

    def _add(self, i: int, x: torch.Tensor, logits: torch.Tensor):
        plain = x @ self.weights[i]
        if self.training:
            self.square[i] += x.T @ x
            self.cross[i] += x.T @ (logits - plain)
            return
        wanted = logits.topk(TOP_K).indices[:, :, None]
        for j, guess in enumerate((plain, plain + x @ self.shift[i])):
            self.hits[j] += (wanted == guess.topk(TOP_K).indices[:, None]).sum()
        self.seen += wanted.numel()

    def solve(self):
        eye = torch.eye(self.square.shape[1])
        for i, square in enumerate(self.square):
            ridge = RIDGE * square.diagonal().mean() * eye
            self.shift[i] = torch.linalg.solve(square + ridge, self.cross[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tokens", type=int, default=16384, help="of each training text")
    args = ap.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(str(resolve_snapshot()))
    assert tokenizer is not None

    def windows(text: str, limit: int) -> list[list[int]]:
        ids = tokenizer.encode(text, add_special_tokens=False)[:limit]
        step = WINDOW - 1
        return [
            [tokenizer.bos_token_id, *ids[a : a + step]]
            for a in range(0, len(ids), step)
        ]

    with open_n300() as mesh:
        model = Gemma4TT(mesh, max_batch=1, max_seq_len=2 * WINDOW)
        tables = model.allocate_kv_cache(1, 2 * WINDOW)
        fit = Fit(model)

        def run(ids: list[int]):
            tokens = torch.tensor(ids)
            for a in range(0, len(ids), gemma4.PASS_TOKENS):
                end = min(a + gemma4.PASS_TOKENS, len(ids))
                fit.tokens = end - a
                model.prefill(tokens[:end], a, tables[:, 0])

        for text in (
            session("fix-bug"),
            session("feature"),
            texts(list(Path("docs").rglob("*.md"))),
            texts(list(Path("src/tt_models/common/ops").glob("*.py"))),
        ):
            for ids in windows(text, args.tokens):
                run(ids)
        fit.solve()
        fit.training = False
        held_out = windows(session("explain"), WINDOW)
        for kind in json.loads(
            Path("scripts/accuracy/eval_windows.json").read_text()
        ).values():
            held_out += kind
        for ids in held_out:
            run(ids)
    plain, fitted = (fit.hits / fit.seen).tolist()
    print(f"selected experts that were guessed: {plain:.1%} plain, {fitted:.1%} fitted")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fit.shift, args.out)


if __name__ == "__main__":
    main()

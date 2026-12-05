#!/usr/bin/env bash
# Run from the tt-models root with the pinned Google BF16 snapshot directory.
set -euo pipefail
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 pixi run python - "$@" <<'PY'
"""Cache FP32 logits from the original BF16 checkpoint for all three runs."""

import argparse
import runpy
from pathlib import Path

import torch

from tt_models.models.gemma4.checkpoint import Checkpoint
from tt_models.models.gemma4.reference import Reference, attention_masks

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("snapshot")
args = parser.parse_args()

compare = runpy.run_path("scripts/accuracy/compare.py")
qat = Checkpoint()
offsets = (0, 1024, 2048, 3072)
cache = Path("cache/ref")
cache.mkdir(parents=True, exist_ok=True)
positions = torch.arange(256)
model = Reference(Checkpoint(args.snapshot))
ids = compare["segments"](qat, list(offsets), len(positions) + 1)
mask = attention_masks(len(positions), model.config.sliding_window)
hidden = [model.embed(window[:-1]) for window in ids]
for index in range(model.config.num_hidden_layers):
    layer = model.load_layer(index)
    hidden = [model.layer_forward(layer, x, positions, mask) for x in hidden]
    del layer
    print(f"layer {index} done", flush=True)

for offset, state in zip(offsets, hidden, strict=True):
    offset_tag = f"-at{offset}" if offset else ""
    path = cache / f"readme-bos{offset_tag}-n256-from127-L30-original-4d7ae4-fp32.pt"
    torch.save(model.logits(state[:, 127:]), path)
PY

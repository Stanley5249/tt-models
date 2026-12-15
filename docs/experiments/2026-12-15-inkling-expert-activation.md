# Fuse Inkling's expert activation

Inkling 2 Mini's experts use `cap(gate, 4) * sigmoid(gate) * cap(up, 25)`. The sigmoid sees the raw gate. Existing routed kernels use GELU or SiLU. Neither computes this activation.

The [custom kernel](../../src/tt_models/common/ops/kernels/inkling_swiglu_compute.cpp) reads the gate and up projection tiles, computes both softcaps and the sigmoid in FP32 destination registers, then packs the result once to BF16. The first implementation used one tile per register window. The current implementation groups two tiles when a worker has two or more, so the pair shares one NoC read barrier, one write flush and one set of math initializers. The odd tile keeps the same math.

## Simulator checks

Checks used TTNN 0.83.0+conda.2 and TTSim 1.16.0+conda.1 on simulated Wormhole. Run against a single chip or both chips after configuring the simulator library and descriptor:

```sh
TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1 \
  pixi run pytest -m device tests/test_inkling2_activation.py
```

The test uses seeded BF16 gate and up tensors at 1 × 32, 32 × 576 and 65 × 1,152. It covers values near zero, both softcaps, a raw gate of −80, and a padded shape with odd tile groups. It compares with PyTorch FP32 followed by one BF16 cast. The absolute floor accounts for results near zero below 2e-36 that the simulator rounds differently.

The two-chip comparison used expert 0 in layers 6 and 20 of [Inkling 2 Mini at 5703cc2](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c). Both projections used 32 seeded BF16 rows and the complete expert dimensions. Layer 6 used BFP4 repacking. Layer 20 used BFP8 repacking. The activation reference starts from the BF16 gate and up tiles returned by TTNN matmul, then runs the same FP32 formula and casts to BF16.

| Layer | Fused relative L2 | Nine unfused TTNN operations relative L2 |
| --- | ---: | ---: |
| 6 | 0 | 0.00445 |
| 20 | 0 | 0.00459 |

## What this saves

Against nine separate pointwise calls materializing BF16 tensors in DRAM, one fused call changes the activation-only tile traffic from 20 reads and writes to three. That is 40 KiB to 6 KiB per 32 × 32 result tile. This is a data-movement count for the separate-op baseline. It does not count expert weights or show a model speedup.

The remaining step is to use the same activation at the gate/up matmul's destination inside the routed experts. That would remove the separate operation's activation traffic as well. Measure the integrated expert kernels on N300d before judging the decode or live Pi target. The simulator tests do not validate the original checkpoint's quantization quality or the full model.

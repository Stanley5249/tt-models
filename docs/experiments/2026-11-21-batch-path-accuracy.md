# Why Gemma 4 could change greedy tokens at batch 4

Batch 1 used different kernels from batches 2 to 4. Both paths had similar accuracy against FP32, but a near tie could change which token won.

These runs predate the [BOS correction](2026-12-05-gemma4-accuracy-protocol.md). Compare KL only within the same protocol.

`ef42b5c`. `scripts/compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <k> --batch <B>`: every row decodes the same teacher-forced text; row 0 is scored against fp32. 3 seeds per path.

| Path                                                   | Mean KL | Mean top-1 |
| ------------------------------------------------------ | ------: | ---------: |
| batch 1 (fused compact-FP32 path)                      |   0.457 |      0.758 |
| batch 4 (batched streams, generic attention and norms) |   0.423 |      0.772 |

Equal within the noise, and each is about 0.44 KL from fp32. At a flat position the two can still disagree with each other by as much: KL 0.50 between the batch-1 and batch-4 logits of a 3,500-token code prompt.

No accuracy reason to prefer one path. Batch invariance is not promised (vLLM does not promise it on other backends either), so a greedy request can continue differently at a near-tie when it shares decode steps. `serve_check.py`'s isolation check allows that divergence (`c188deb`).

[Per-seed results and batch settings](2026-11-21-batch-path-accuracy/batch-path/README.md)

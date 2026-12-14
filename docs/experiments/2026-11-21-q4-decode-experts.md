# Q4_0 experts improved batch-1 decode accuracy

Keeping the QAT checkpoint's integer weights and scales lowered mean KL from 0.457 to 0.286. This mode supported standalone batch-1 decode. The later [original BF16 checkpoint](2026-12-05-gemma4-weight-sources.md) has no Q4_0 grid.

These runs predate the [BOS correction](2026-12-05-gemma4-accuracy-protocol.md). Compare KL only within the same protocol.

`64b8375`. TT-Metal has no Q4_0 or int4 tile format on Wormhole (`MxInt4` and `MxFp4` unpack only on Quasar), so the kernels (`gemma4_tt/tt/expert_q4.py`, `gemma4_tt/tt/kernels/expert_q4_*`) keep the integers in BFP4 tiles, which hold -7..7 exactly, and the steps as BF16 tiles. The rare -8 (0.2% of values, 6% of blocks) is clamped to -7. Device accuracy by `scripts/compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <k> [--precision expert_q4=1]`, 3 seeds each; kernel checks and times by `scripts/bench_q4_stream.py` with tt-scope captures; host emulation by `scripts/q4_emulation.py`.

Device decode against fp32:

| Experts                | KL per seed           | Mean KL | Mean top-1 |
| ---------------------- | --------------------- | ------: | ---------: |
| BFP4 (served)          | 0.438 / 0.479 / 0.454 |   0.457 |      0.758 |
| Q4_0, -8 clamped to -7 | 0.302 / 0.215 / 0.341 |   0.286 |      0.813 |

Host emulation agrees on the ranking:

| Experts                             | fp32 compute, 2,048 tokens | BF16 compute, 512 tokens |
| ----------------------------------- | -------------------------: | -----------------------: |
| `q4exact` (q * s)                   |                      0.025 |                    0.174 |
| `q4shift` (+1 offset where it fits) |                      0.086 |                        - |
| `q4clamp` (the device kernels)      |                      0.110 |                    0.250 |
| `bfp4` (served)                     |                      0.197 |                    0.347 |

Kernels, layer 0, one token: gate|up output SNR 16-19 dB (BFP4) against 28-34 dB (Q4), down 20-25 against 35-40 dB; device time 47.8 -> 60.7 us and 27.7 -> 41.2 us, about 0.8 ms per token at batch 1 (4%). The Q4 outputs match host math on the clamped integers to 52 dB, so the remaining gap is the clamp. tt-scope drove three kernel changes: doubling local copies of one zero tile (82 -> 6 us of zero-fill), reading steps one slot at a time, and keeping the stock 11-step reader. A +1 offset per block would store 95% of the -8 blocks exactly but recovered only 0.024 of the 0.085 clamp loss.

The Q4 run also [processed each prompt row through the decode kernels](https://github.com/Stanley5249/tt-models/blob/64b8375b454372a561e1f575d29cc22cf51d9a7a/gemma4_tt/tt/moe.py#L546-L549). That was too slow for serving. The fast [sparse prefill path](2026-11-21-q4-prefill-dequant.md) could not apply Q4 scales, and two copies of the experts would not fit in DRAM. We kept `Precision(expert_q4=True)` for accuracy checks only. The multi-row implementation removed this mode in `bd73eeb`.

[Saved results](2026-11-21-q4-decode-experts/): `decode-{bfp4,q4}-k{1,2,3}.json`, `emulation-fp32-2048.json`, `emulation-bf16-512.json`.

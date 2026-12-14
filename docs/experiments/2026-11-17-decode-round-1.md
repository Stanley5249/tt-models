# Gemma 4 round 1: faster single-user decode and prefill

Standalone decode fell from 49.7 to 32.9 ms and median time per output token more than halved. The accuracy checks showed no regression.

Baseline `5101e0e`, final `5887694`, one N300d, BFP4 experts and BFP8 elsewhere. `scripts/bench_decode.py --trace` (available at `5887694`) for standalone decode, `bench.sh` (last at `da811f2`) for vLLM serving, `compare.py --perturb` with 3 seeds for accuracy. Microbenchmarks `bench_sparse_matmul.py`, `bench_dram_sharded.py`, `bench_norm.py` and `bench_moe_compute.py` (all last at `da811f2`).

| Measurement               | Baseline |    Final |
| ------------------------- | -------: | -------: |
| Standalone batch-1 decode |  49.7 ms |  32.9 ms |
| Single-user TPOT, median  |  74.8 ms |  35.2 ms |
| Single-user TPOT, mean    | 74.71 ms | 35.18 ms |
| TTFT for 2,048 tokens     |   5.36 s |   1.46 s |
| Decode KL, 3 seeds        |    0.390 |    0.384 |
| Prefill KL, 3 seeds       |    0.226 |    0.228 |

Row-major logits cut readback from 9.1 to 0.6 ms. Expert-major prefill sped up TTFT by 3.6x. We also fused the router, widened the gate|up grid, fused QKV post-processing and decoded only active rows.

Not kept: a 4-way LM head split, DRAM-sharded QKV (slower with its conversion), `addcmul` in RoPE, `moe_compute` (needs expert parallelism, 132 us per layer at batch 1) and BFP8 experts (do not fit).

All listed changes kept. The remaining time sat in the expert sparse matmuls (about 80 GB/s), which led to the custom streams of [round 2](2026-11-19-decode-round-2.md).

[Saved results](2026-11-17-decode-round-1/): [report](2026-11-17-decode-round-1/report.md) (the original write-up), serving runs (`baseline-*`, `opt1`, `final`; on 2026-11-23 three `final` runs that round 2 had overwritten were restored from `d775003`), standalone decode JSON, and the accuracy runs of each commit.

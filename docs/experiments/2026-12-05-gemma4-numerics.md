# Why we switched Gemma 4 to HiFi3

HiFi3 avoided a known Wormhole computation error. We also tested [Xylolabs experts](2026-12-05-xylolabs-bfp4.md) with the dense MLP still in BFP8. The mixed checkpoint gave no measurable KL gain. These measurements predate the [BOS correction](2026-12-05-gemma4-accuracy-protocol.md).

The FP32 reference uses [Google's unquantized QAT export](2026-12-05-gemma4-weight-sources.md#which-checkpoints-we-compared) (`f1e06d`). The precision results here apply to QAT. The server later switched to the [original BF16 checkpoint](2026-12-05-gemma4-weight-sources.md).

2026-12-05, N300d, `feat/gemma4-accuracy`. d79dd07 is the base (`feat/vllm-tenstorrent` plus the Xylolabs record) and 5e8de4 changes every HiFi4 to HiFi3. Device accuracy uses the [accuracy record](2026-12-01-gemma4-accuracy.md)'s command with seeds 0-5:

    pixi run python scripts/accuracy/compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <k> [--model <dir>] --out <file>

The mixed checkpoint is a local folder of links to Google's f1e06d shards and Xylolabs' `bfp4-mlp` shards, with an index that maps `experts.gate_up_proj`, `experts.down_proj` and `router.per_expert_scale` of all 30 layers to Xylolabs. `scripts/accuracy/emulate_weights.py` (`git show 89d10a:scripts/accuracy/emulate_weights.py`) runs the fp32 HF layers on the CPU over the same four segments, with only the weights rounded as the device stores them, and scores them against the same cached fp32 reference. It rounds BFP in torch with round to nearest even, so it can run next to a device job. One run per variant, seed 0 only.

## Which operations used HiFi4

TT-Metal warns that HiFi4 with fp32 accumulation is less accurate on Wormhole. The cause is [tenstorrent/tt-metal#38306](https://github.com/tenstorrent/tt-metal/issues/38306): with `matmul_block`, HiFi4 and fp32 destination accumulation, rare outputs come out off by a power of two. It is a hardware bug, fixed only on later chips, and TT's own models use HiFi3. Gemma 4 used HiFi4 with fp32 accumulation in attention, the norms, the router, the heads and sampling. HiFi3 drops only the fourth fidelity phase, the product of the low bits of both operands, about 2^-12 relative.

Device decode against fp32, 516 positions per seed:

| Code         | KL per seed (0-5)                             | Mean KL | Mean top-1 |
| ------------ | --------------------------------------------- | ------: | ---------: |
| Base, HiFi4  | 0.333 / 0.363 / 0.383 / 0.360 / 0.377 / 0.388 |   0.367 |      0.789 |
| HiFi3        | 0.388 / 0.414 / 0.411 / 0.366 / 0.299 / 0.390 |   0.378 |      0.774 |
| Mixed, HiFi3 | 0.409 (seed 0 only)                           |       - |      0.775 |

Seed 0 of the base matches the accuracy record's KL and top-1 at every position. The paired difference HiFi3 minus base is +0.011 KL with a standard error of 0.020 over six seeds, so the fidelity change has no measurable effect on accuracy.

## Standalone timing and serving

Timing, base then HiFi3 twice in turn, with the CPU governor at `powersave` for both. Decode by `scripts/bench/decode.py --batches 1 16 --steps 100`, prefill by `scripts/bench/prefill.py --lens 128 1024 2048 --repeat 3`:

| Measure                    |    Base |   HiFi3 |
| -------------------------- | ------: | ------: |
| Decode step, batch 1, fed  | 10.0 ms | 10.0 ms |
| Decode step, batch 16, fed | 30.6 ms | 28.1 ms |
| Prefill, 128 tokens        |   93 ms |   93 ms |
| Prefill, 1024 tokens       |  352 ms |  351 ms |
| Prefill, 2048 tokens       |  721 ms |  721 ms |

Each value is the mean of the two runs, which agree within 2%. With the governor at `powersave` on both runs, batch 16 decode was 8% faster with HiFi3 and nothing else moved. Which op gained was not profiled.

Served with `just serve-gemma4` (vllm-tenstorrent 880b05, Python frontend), HiFi3 passes every `serve_check.py` check, tool choice included. The comparison is across builds: the new backend in the [backend record](2026-12-05-vllm-tenstorrent-backend.md) ran the base code with the Rust frontend, on the same day and governor:

| Point (`bench_tis.py`, mean of 3 runs) | TTFT record | TTFT HiFi3 | TPOT record | TPOT HiFi3 |
| -------------------------------------- | ----------: | ---------: | ----------: | ---------: |
| 1 user, 128 in                         |      148 ms |     150 ms |      9.6 ms |     9.5 ms |
| 16 users, 128 in                       |     1291 ms |    1264 ms |     28.7 ms |    28.5 ms |
| 16 users, 1024 in, sampled             |     3702 ms |    3708 ms |     47.2 ms |    47.2 ms |

The agentic benchmark (`bench_agentic.py`, one run each) gave TTFT 0.640 s and TPOT 10.8 ms at 1 client, against 0.634 s and 10.9 ms. At 4 clients it gave TTFT 1.09 s, inside the record's range of 0.89-1.28 s, and TPOT 19.0 ms, below its range of 22.2-25.1 ms; 37 of 8,125 gaps lasted over 100 ms, against 99-148, and the longest took 654 ms. One run at 4 clients does not resolve a difference, given the record's spread. The `bench_tis.py` points are within noise, so the standalone batch 16 gain does not show at the 16-user point, where decode steps share time with prefill.

## How much error came from the weights

Weights only, fp32 compute, seed 0:

| Weights                                    |    KL | Top-1 |
| ------------------------------------------ | ----: | ----: |
| As on the device: BFP8 dense, BFP4 experts | 0.382 | 0.775 |
| BFP8 dense, Xylolabs GPTQ experts          | 0.386 | 0.779 |
| BFP8 dense, Q4_0 experts with -8 clamped   | 0.152 | 0.876 |
| BFP8 dense, exact experts                  | 0.214 | 0.839 |

Rounding the weights alone gives 0.382, inside the device's spread of 0.30-0.41. The rest of the device's compute, such as BF16 activations, the BFP8 KV cache and the reductions, adds no KL this protocol can resolve. The loss is the expert format, as the [weight formats record](2026-11-17-weight-precision.md) found at other lengths. Xylolabs' GPTQ experts do not reduce it: 0.386 in emulation, 0.409 on the device against 0.388 for the same seed with Google's experts. The two Q4_0 rows differ by less than one run's noise of 0.04-0.07.

## What we kept

HiFi3 is kept as a correctness fix: it removes a known wrong-result path at no measurable accuracy cost, and standalone batch 16 decode was 8% faster under `powersave`. The cross-build `bench_tis.py` points stay within noise, and the 4-client agentic run is unresolved. The mixed checkpoint is rejected because it brings no KL gain, so GPQA was not run. In this emulation, experts on their Q4_0 grid cut the weight-only KL from 0.382 to 0.15-0.21 (one seed), and the [Q4_0 decode experts](2026-11-21-q4-decode-experts.md) record measured 0.457 to 0.286 on the device. Serving them needs the [decode kernels](2026-11-21-q4-decode-experts.md), which are not on this branch, and an expert-major prefill matmul that dequantizes inside ([prefill dequantization](2026-11-21-q4-prefill-dequant.md)). That is deferred as a separate project.

[Saved results](2026-12-05-gemma4-numerics/): `accuracy/{base,hifi3}-p<k>.json`, `accuracy/mixed-p0.json`, [emulate.json](2026-12-05-gemma4-numerics/emulate.json) with rows per variant, `timing/` with the decode JSON lines and prefill results of each run, and [serving.json](2026-12-05-gemma4-numerics/serving.json) with every `bench_tis.py` run and both agentic summaries.

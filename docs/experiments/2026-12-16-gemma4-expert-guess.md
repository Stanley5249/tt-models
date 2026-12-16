# Guessing the experts before the attention ends

One user decodes 3% faster, from 10.05 to 9.73 ms a step, when the prefetcher reads expert weights that a linear map guesses from the attention's input. The tokens are identical. We predicted 9.0 to 9.1 ms, so most of the expected gain is missing. The guess is off by default because it needs a fitted file and a larger kernel ring for 3%.

2026-12-16, N300d, power profile `performance`, branch `perf/gemma4-speculative-experts`. Step times are means of 500 chained sampling steps from `scripts/bench/decode.py --text docs/serving.md`. Times of ops and bytes of DRAM come from the [flight recorder](https://github.com/Stanley5249/tt-metal/blob/feat/flight-recorder-fork/fork/maintenance.md#flight-recorder) and its register samples.

## The idea

A step reads about 1.75 GB from DRAM. It waits for the expert weights, which nobody can read before the router has chosen. The [early reads](2026-12-16-gemma4-early-reads.md) start at the MLP and gain nothing for one user. DRAM is almost idle earlier, during the attention.

The router sees the residual stream after the attention. The attention changes that stream little, so the stream before it already ranks most of the same experts high. A wrong guess costs a read and never changes a result, because the expert op reads whatever is missing.

| Guess of eight experts          | Selected experts found, text outside the fit |
| ------------------------------- | -------------------------------------------: |
| The router's own weights        |                                        75.3% |
| Plus a least-squares correction |                                        86.7% |

`scripts/bench/expert_guess.py` fits the correction and prints these shares.

## Result

| Round | Without, ms | With, ms |
| ----- | ----------: | -------: |
| 1     |      10.057 |    9.637 |
| 2     |      10.045 |    9.779 |
| 3     |      10.043 |    9.764 |

The expert op got shorter, as predicted, but its neighbors got longer. SDPA decode went from 26 us to between 37 and 40 us in a layer, and the dense MLP takes 3 to 4 us more.

SDPA decode reads 0.9 MB of KV cache in every layer, and the guessed units now cross the same DRAM channels at the same time. The prediction counted the attention as free time. It was free of weights, not of reads.

The prefetcher sends a unit in pieces so that its ring never waits long. A smaller piece helps a little: 9.71 ms with two pieces, 9.68 with four and 9.64 with eight, against 9.89 without a guess, all with the recorder on.

## What did not work

**Guessing on the global layers too.** Nothing changed. Their attention reads more KV cache, so less time is left.

**A larger kernel ring for everyone.** Each core keeps the kernels of recent programs in a ring in L1. The expert op with the guess no longer fits in 172 KB together with the programs since its last run. The dispatcher then sends its kernels again in every layer, which takes 45 to 93 us. At 184 KB the kernels still do not fit, and 192 KB leaves three tests with larger batches 7.3 KB short of L1. So only a mesh that guesses opens with 202 KB.

**Smaller kernels.** Compiling compute kernels with O2 instead of O3 makes them fit, but the expert op gets 11 us slower per layer and the step takes 10.3 to 10.4 ms. With O2 for only the three largest kernels, 1, 4, 8 and 16 users take 9.87, 15.46, 19.94 and 31.37 ms, against 9.70, 15.49, 20.07 and 31.34 with O3. Os does not compile the compute libraries.

## A side result

Jobs of the routed experts now hold only the place of a unit, and the kernel looks its weight up in the route table. That frees 16 KB of L1 per core at 1024 tokens of prefill. It is on for everyone.

## What is left

120 tok/s needs 8.33 ms. The guess shows that moving reads to another moment is nearly used up, because DRAM now has little idle time. Fewer bytes are the next candidate:

- **A coarse LM head.** The head reads 392 MB in 1.64 ms. Scoring all tokens with BFP4 weights and rescoring the best 256 of each chip with BFP8 loses at most 6.5e-9 of the probability in our offline check. The estimate is 0.7 ms less per step. Nobody has built it.
- **One program for the MLP and the experts**, as in the early-read notes.

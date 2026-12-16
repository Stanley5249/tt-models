# Reading expert weights during the MLP

Four users now decode about 2% faster and eight about 1%, with identical logits. One user gained nothing, so a step of 8.33 ms (120 tok/s) is still out of reach. The measurements also correct what we believed about the prefetcher.

2026-12-16, N300d, power profile `performance`, branch `perf/gemma4-decode`. Step times are means of chained sampling steps from `scripts/bench/decode.py`. The times inside ops come from the [flight recorder](https://github.com/Stanley5249/tt-metal/blob/feat/flight-recorder-fork/fork/maintenance.md#flight-recorder) at level 3, with the marks of [marks.patch](2026-12-16-gemma4-early-reads/marks.patch) in the kernels. The patch applies to this branch and needs a TTNN build with the recorder.

## What the prefetcher waits for

The [failed fusion attempts](2026-12-01-gemma4-ff-fusion.md) ended with the claim that a step is bound by how the prefetch ring and the experts share DRAM. They asked for three times that nobody had measured. One recording has them, for one user:

| Per step of 10.0 ms                               |    Time |
| ------------------------------------------------- | ------: |
| The prefetcher stops because the experts read     |  1.4 ms |
| The prefetcher stops because its rings are full   |  3.1 ms |
| A compute kernel waits for weights from the rings | 0.03 ms |

The rings are ahead of the ops almost all the time. So a deeper ring, more prefetch reads in flight or a third worker per bank cannot help the current model, and the earlier failures of all three agree with that. DRAM is idle for part of the attention and the MLP.

## Where a layer spends its time

| Op of a layer, one user               |       us |
| ------------------------------------- | -------: |
| QKV                                   |       16 |
| q/k/v norm and RoPE                   | 23 to 26 |
| KV update                             |       14 |
| SDPA decode                           |       35 |
| Concat heads, O projection and norms  | 33 to 40 |
| Dense MLP, with the router next to it |       37 |
| Experts                               |       98 |

Inside the MLP op, the router has chosen the experts at 18 us, the matmuls end at 21 us and the exchange between the chips ends at 28 us. In the expert op, the reads take from 3 to 69 us. The exchange ends at 78 us and three rounds of norms take the last 20.

## Reading early

The MLP's weights come from the rings, so its workers have nothing to read from DRAM. Once the router has written its routing, it now tells them. They read the first down blocks of the chosen experts into a buffer that the expert program uses as its own circular buffer.

We tried several numbers of blocks. The first pass over the experts uses up to eight.

| Blocks read early | One user, ms | Four users, ms |
| ----------------: | -----------: | -------------: |
|     0, other runs |        10.00 |          15.95 |
|                 2 |         9.93 |          15.97 |
|                 3 |         9.99 |          15.86 |
|                 4 |        10.08 |          15.72 |
|                 5 |        10.12 |          15.68 |
|                 6 |        10.18 |          15.69 |
|                 8 |        10.17 |          15.82 |

With one user, the experts get shorter but the MLP gets longer by as much. Its exchange takes 11 us instead of 7 as soon as reads run beside it. With more blocks the reads outlast the MLP, so eight blocks move the end of the MLP op from 37 to 53 us and that of the expert op only from 98 to 87 us.

Five blocks against none, in three rounds that alternate between the two. The first three rows use the build with the recorder, with the recorder off. The other rows use the released TTNN wheel that this project pins, and compare with `d3b8982`.

| TTNN           | Users | Before, ms          | After, ms           | Difference |
| -------------- | ----: | ------------------- | ------------------- | ---------: |
| Recorder build |     4 | 16.03, 16.03, 15.90 | 15.74, 15.66, 15.59 |      -2.1% |
| Recorder build |     8 | 21.27, 21.35, 21.16 | 21.12, 21.09, 21.11 |      -0.7% |
| Recorder build |    16 | 31.12, 31.12, 31.11 | 30.92, 31.21, 30.99 |      -0.2% |
| Pinned wheel   |     1 | 10.04, 10.03, 9.87  | 10.03, 10.03, 10.00 |        off |
| Pinned wheel   |     2 | 12.15, 12.30, 12.30 | 12.27, 12.23, 12.28 |        off |
| Pinned wheel   |     4 | 15.89, 16.01, 16.02 | 15.61, 15.73, 15.74 |      -1.8% |
| Pinned wheel   |     8 | 21.23, 21.34, 21.36 | 21.07, 21.08, 21.13 |      -1.0% |
| Pinned wheel   |    16 | 31.00, 31.05, 30.98 | 31.11, 31.07, 31.06 |        off |

Greedy steps on the pinned wheel gain as much, again in three alternating rounds:

| Users | Before, ms          | After, ms           | Difference |
| ----- | ------------------- | ------------------- | ---------: |
| 4     | 15.09, 15.20, 15.23 | 14.76, 14.77, 14.88 |      -2.4% |
| 8     | 20.83, 20.91, 20.93 | 20.64, 20.68, 20.68 |      -1.1% |

The logits are identical to the last bit. We hashed them for 820 steps with four and eight users, with random prompts, before and after the change. The quick suites for Gemma 4 and Qwen4, which shares the code, repeat every KL row and token of the baseline.

So the change runs for four to eight users. The gain at 16 is within the noise, because the first blocks are a small part of what 16 users read.

## What did not work

Another gate/up read in flight for the expert reader changed nothing, at 10.01 to 10.07 ms, and its third buffer no longer fits L1 with four users. The slowest banks already deliver 19.5 GB/s to the experts. The LM head reads them at 20.2 GB/s, the best rate we know. Only fewer bytes, or an even load over the banks, can shorten the expert reads.

## What is left for one user

- Run the router inside the program of the O projection, as Qwen4 does, so the experts are known when the MLP begins.
- Run the MLP inside the expert program, so that one exchange and one set of norms serve both.

The recording bounds the saving of both together at about 35 us per layer, or 1 ms per step. That would reach about 110 tok/s. Smaller candidates are the reader of the q/k/v norms and the scan for selected experts, which reads one half-word at a time.

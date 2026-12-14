# Combining the two Gemma 4 decoders

We shipped the integrated backend with a 16-user limit. It combines the packed decode kernels from A (`perf/gemma4` at `c9266f7`, developed without tt-scope) with the vLLM cache manager from B (tt-models `main` at `dfd1970`). A came from a separate experiment. This repository contains [the port](https://github.com/Stanley5249/tt-models/tree/bd73eeba51a498ed29c11389311fa7be2a928d13/src/tt_models/models/gemma4/ops), but does not contain commit `c9266f7`. We kept exact greedy selection at every batch size.

## Which implementation supplied each component

| Component | Taken from | Why |
| --- | --- | --- |
| Decode programs: packed tiles as high as the batch, chip exchange inside the programs, per-chip placement by NoC link load, fixed-weight prefetch on a second sub-device | A (`ops/` at `c9266f7`) | They share one layout and one synchronization scheme; the separate A archive reported 8.84 ms single-user TPOT. Only [B's 16.09 ms](2026-11-25-decode-readback-audit.md) can be checked here |
| Prefill: passes of 1,024 rows, experts on their own tokens, separate MLP and expert all-reduces, MLP down blocking | A | The packed expert weights serve prefill and decode; a second copy for B's prefill does not fit DRAM |
| KV cache: vLLM's hybrid manager owns every layer | B (`kv_cache.py`) | No model-owned sliding pool, so preemption, prefix hits and row moves need no adapter state |
| Greedy: full head with block maxima, lowest ID on ties | A's 8-32-row path, now at every batch size | Exact; A's BFP4 coarse head with rescoring for 1-4 rows could miss the best token and is removed |
| Device sampling (top-k <= 64, top-p, seeded by position), async decode (plugin contract 1) | A | Sampled 128/128 steps no longer read full logits |
| Package layout, adapter setup, tool parser, serving checks | B |  |

Removed with the old path: B's stream kernels (boundary, router, expert, MLP, q/k RoPE, LM head), the host top-k sampler, the experimental Q4_0 experts and their checks, and A's sliding pool, ring tables and coarse head. Batched capacity stays at 16 users; see the stall below.

## How we compared the servers

2026-11-29, N300d, branch `feat/gemma4-integration` (the port is `bd73eeb`). Baseline `main` at `dfd1970`, run from a `git archive` copy through `PYTHONPATH` with its own justfile. One server at a time, the candidate first; each serving point has one discarded warm-up and three seeds.

    pixi run python scripts/serve/bench_tis.py <label> c1-128-128-n8 c16-128-128-n64-sampled c1-2048-128-n4 c16-1024-256-n32-sampled
    pixi run python scripts/accuracy/compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <k>   # k = 0, 1, 2
    pixi run python scripts/accuracy/greedy_check.py --steps 100
    pixi run python scripts/bench/decode.py --batches 1 4 --steps 100
    pixi run python scripts/bench/stress.py --rows 16 --waves 200

"-sampled" uses the checkpoint's generation config (temperature 1, top-k 64, top-p 0.95); the random dataset gives every request its own prompt.

## Serving latency and throughput

Serving, mean of three seeds:

| Point                       | `dfd1970` TPOT, tok/s, TTFT | Candidate TPOT, tok/s, TTFT |
| --------------------------- | --------------------------- | --------------------------- |
| 1 user, 128/128             | 16.05 ms, 55.8, 257 ms      | 9.78 ms, 93.9, 121 ms       |
| 16 users, 128/128, sampled  | 49.87 ms, 257.0, 1.63 s     | 35.23 ms, 372.6, 1.02 s     |
| 1 user, 2048/128            | 16.98 ms, 37.4, 1.27 s      | 10.47 ms, 62.2, 0.73 s      |
| 16 users, 1024/256, sampled | 79.28 ms, 161.8, 5.04 s     | 53.45 ms, 250.9, 2.61 s     |

Repetitions differed by less than 1%. The p99 gap between tokens fell from 1,421 to 424 ms at 16 users with 1,024-token prompts and stayed within 2 ms elsewhere ([serving.json](2026-11-29-gemma4-integration/serving.json)). No request failed.

## Accuracy and request isolation

Decode accuracy against fp32, 512 decode positions per seed (seed 0 has identical inputs on both sides; seeds 1 and 2 add each version's own 2^-9 embedding noise):

|           | Seed 0 KL | Mean KL | Mean top-1 |
| --------- | --------: | ------: | ---------: |
| `dfd1970` |    0.4311 |  0.4408 |      0.763 |
| Candidate |    0.3339 |  0.3605 |      0.794 |

Correctness:

- The greedy step without logits picked the full-logit argmax in all 6,200 row-steps at 1, 2, 4, 8 and 16 rows, over conversations and random tokens, and greedy, full-logit and mixed chains past position 1,024 were equal ([greedy_check.txt](2026-11-29-gemma4-integration/greedy_check.txt)). `test_greedy_head_ties` copies aligned blocks of LM-head columns so that their logits are bit-equal; ties within a chip, across the chips and over the whole vocabulary all return the lowest ID, with and without the logits buffer. (Copying single columns does not tie: BFP8 shares an exponent among 16 neighbouring columns.)
- Device tests: decode against prefill at 1, 4 and 16 rows and past the sliding window; chunked prefill and a prefix hit give bit-equal logits to one prefill; several pieces in one pass, a continuation and a piece longer than a pass are bit-equal to their own prefills; traced and eager steps agree, and row 0's logits and tokens do not depend on the other rows at 4 and 16 rows.
- `serve_check.py` passed on `f5b4e2e`, where the 1-user point repeated at 9.78 ms TPOT ([serve_check.txt](2026-11-29-gemma4-integration/serve_check.txt)): 16 concurrent requests in two rounds matched their solo runs token for token, as did a stream during an 8,192-token arrival, a cancelled stream, a prefix-cache hit and the tool-choice checks. Two new checks passed: 16 seeded sampled requests drew the same 48 tokens concurrently as alone (`seeded_concurrent`), and greedy requests kept their tokens next to logprob, repetition-penalty and top-k 200 requests that force the host sampler (`fallback`). `preempt` with a 0.2 GiB pool passed with one preemption.

## Cost of exact greedy and the KV layout

Standalone chained greedy steps, mean ms ([standalone.txt](2026-11-29-gemma4-integration/standalone.txt)), all in the tt-models environment with the same prompts and identical tokens:

|                        | Batch 1 | Batch 4 |
| ---------------------- | ------: | ------: |
| A with its coarse head |    9.07 |   14.19 |
| A with the full head   |    9.79 |   14.79 |
| Candidate              |    9.96 |   14.83 |

So exact greedy costs 0.7 ms at batch 1 and 0.6 ms at batch 4 against A's shortlist, and vLLM's KV layout costs 0.17 ms at batch 1: the global layers' 128-token blocks are views of the sliding layers' buffers, which need the paged ops' geometry override and two separate K/V updates (a scratch run with per-layer native buffers took 9.75 ms). For scale, `main`'s greedy step at batch 1 took 15.24 ms on 2026-11-25 ([audit](2026-11-25-decode-readback-audit.md)); it was not rerun standalone, because the serving comparison above covers it. A pixi project sets `PYTHONPATH` to its own `src` on activation, which overrides one given on the command line; runs of A's variants therefore had to use the tt-models environment.

DRAM: the weights take 9.08 of 11.87 GiB per chip (8.0 on `main`), because the device holds half of the embedding per chip for chained decode and prefill keeps its own attention and MLP copies. The KV pool default drops from 2.5 to 2.0 GiB per chip, 202,821 token slots.

## Why we stopped at 16 users

A recorded two stalls in about seven 32-user greedy serving runs and one in 147 stress waves at 32 rows; the host waited for a decode step the device never finished, and the cause was not found. A never saw one at 4 users. The integration ships 16 users, which already uses the direct gateway exchange that starts at 16 rows. `stress.py --rows 16 --waves 200` ran 200 waves of 16 prefills and 128 self-feeding steps (every third sampled) without a stall: greedy steps took 29.8 ms on average (at most 32.5), sampled ones 32.2 ms ([stress16.txt](2026-11-29-gemma4-integration/stress16.txt)). This bounds the 16-row stall rate only loosely, since A's 32-row rate was about 1 in 150 waves. 32 users stay disabled until the stall is reproduced and fixed.

The [next profile](2026-12-01-gemma4-decode-profile.md) tested whether an exact shortlist could reduce the cost of greedy selection.

[Saved results](2026-11-29-gemma4-integration/): [serving.json](2026-11-29-gemma4-integration/serving.json) (both servers, every repetition), `accuracy/` (`compare.py` JSON, `cand-p<k>` and `main-p<k>`), [standalone.txt](2026-11-29-gemma4-integration/standalone.txt), [greedy_check.txt](2026-11-29-gemma4-integration/greedy_check.txt), [serve_check.txt](2026-11-29-gemma4-integration/serve_check.txt), [stress16.txt](2026-11-29-gemma4-integration/stress16.txt).

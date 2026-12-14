# Where a single Gemma 4 decode step spent 9.8 ms

After [integration](2026-11-29-gemma4-integration.md), reaching 120 tok/s required a step of 8.33 ms. We kept the full BFP8 vocabulary head because the coarse pass could not safely eliminate enough candidates for exact greedy decoding.

2026-11-30 and 2026-12-01, N300d, CPU governor `performance`, branch `feat/gemma4-integration` at `1e2449e`. Every timing below compares matched runs from the same day, alternating candidate and baseline.

    pixi run tt-scope tracy scripts/profile/workload.py --programs 20000 -- --batch 1 --decode-steps 2 --trace
    pixi run python scripts/bench/decode.py --batches 1 4 16 --steps 300

Per-op times are device firmware cycles of the second traced step on chip 0 ([decode_b1_ops.txt](2026-12-01-gemma4-decode-profile/decode_b1_ops.txt)). The expert-program stages come from temporary `DeviceZoneScopedN` zones in `ff_reader.cpp` and `ff_writer.cpp` (`scripts/profile/expert_zones.py` at `787eb71`).

## Device time and the critical path

The traced step spans 9.77 ms on the device. The chained standalone step takes 9.8-10.1 ms.

| Part               |    Time | Note                                                     |
| ------------------ | ------: | -------------------------------------------------------- |
| 30 decoder layers  | 8.12 ms | 264 us per sliding layer, 1,252 MB per chip, so 154 GB/s |
| LM head            | 1.61 ms | 392 MB per chip at 243 GB/s, close to the DRAM peak      |
| All-gather, finish | 0.03 ms | after the head ends                                      |

One sliding layer, in order along the critical path:

| Stage                                                      |  us |
| ---------------------------------------------------------- | --: |
| QKV from the prefetch ring                                 |  17 |
| q/k/v norm and RoPE (3 cores)                              |  25 |
| KV update and SDPA decode                                  |  42 |
| Concat heads, O projection with exchange and 2 norm rounds |  36 |
| Dense MLP from the ring, router alongside                  |  41 |
| Experts: DRAM reads end                                    |  70 |
| Experts: chip exchange                                     |   7 |
| Experts: 3 norm rounds                                     |  19 |

The expert reads run at about 200 GB/s, because the per-bank load is uneven (7-8 gate/up units and 1-2 down workers per bank). The prefetcher fills the ring during attention and MLP, so their time is latency, not DRAM. The layer needs 169 us at the head's bandwidth, so about 95 us per layer is latency on the critical path.

## Why exact head pruning saved too little

A coarse BFP4 pass and a BFP8 rescore are exact only if a proven bound on |BFP8 logit - BFP4 logit| excludes every other column. For 384 real positions (`scripts/accuracy/head_inputs.py` at `787eb71`: 12 conversation windows and 2 random-token windows, prefill outputs of the final norm), `scripts/accuracy/head_bound.py` emulates both formats on the host:

| Bound | Mean bound | Columns kept, median | Max |
| --- | --: | --: | --: |
| Cauchy-Schwarz, ‖h‖ ‖w8 - w4‖ per column | 22.9 | 181,049 | 262,144 |
| Group Hölder, Σ\|h\| max\|w8 - w4\| over 16 columns | 27.8 | 255,858 | 262,144 |
| Realised max error x 1 (not a proof) | 4.9 | 1 | 507 |
| Realised max error x 2 (not a proof) | 9.8 | 1 | 20,969 |

The top logit averages 32.8 and ‖h‖ averages 211. The mean realised error is 0.39, but a bound has to cover the worst case, which is about 50 times larger. A low-rank coarse pass with a residual Cauchy-Schwarz bound (`scripts/accuracy/head_lowrank.py`) kept every column at ranks 128 to 1,024, because the top 1,024 directions hold only 34% of h's energy. The host emulation differs from the device logits by up to 0.10, which does not change these counts. So no provable bound prunes the head usefully. The 0.7 ms that A's coarse head saved needs a shortlist that can miss.

## Latency changes we reverted

| Change | Expected | Measured, batch 1 |
| --- | --: | --- |
| SDPA `max_cores_per_head_batch` 1, 2, 4, 6 instead of 3 (sliding) and 12 (global) | -0.2 ms | 9.76-10.00 against 9.84 ms at 128 tokens; 10.86-12.86 against 10.63 ms at 2,048 |
| q/k/v norm and RoPE split over 4 cores per tensor (bit-equal output) | -0.3 ms | 10.10 against 10.01 ms: compute shrank, but the reader of some cores took 19 us, because 12 cores issue 32-byte reads to the same QKV pages |
| LM-head hubs swap their pairs through the gateways, without the all-gather | -0.03 ms | device span 9.77 to 9.74 ms; 10.06 against 10.00 ms chained ([head_exchange_ab.txt](2026-12-01-gemma4-decode-profile/head_exchange_ab.txt)), within noise |

The q/k/v split showed that `pack_tile` without `out_of_order_output` ignores its page index, so a kernel that packs a subset of pages has to pass `pack_tile<true>`.

## What the profile justified

Keep the full BFP8 head and exact greedy. Exact pruning is not viable for this head. The 1-user step stays at the integration's 9.8 ms, 102 tok/s. None of the changes tried saves more than the run-to-run noise of about 0.07 ms.

The largest saving the profile supports is to run the dense MLP inside the expert program. The MLP needs 41 us of latency while DRAM idles, and the expert reads are DRAM-bound for 70 us, so one program could hide the MLP behind those reads. The MLP's own exchange would also go away, and its norm round would merge into the expert tail's first round. That would save about 40 us per layer, 1.2 ms per step, close to 8.5 ms. It needs two output accumulators for the separate post-MLP and post-expert norms, a BFP8 ring source next to the BFP4 DRAM experts, a double-width exchange and a two-sum norm round. Folding the dependent norm rounds of the attention and expert tails into one reduction each, by expanding the sums of squares, would save about 0.4 ms more and changes the bits.

[Saved results](2026-12-01-gemma4-decode-profile/): [decode_b1_ops.txt](2026-12-01-gemma4-decode-profile/decode_b1_ops.txt) and [head_exchange_ab.txt](2026-12-01-gemma4-decode-profile/head_exchange_ab.txt). The scripts were removed after `787eb71`; read them with `git show 787eb71:<path>`.

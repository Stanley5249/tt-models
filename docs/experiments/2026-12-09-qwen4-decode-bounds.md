# Qwen4 decode bounds, round 4: where a step goes and what 150 tok/s needs

**Question.** With reliable device timing, where does a decode step of one lane spend its time, how far is it from the DRAM bound, and which changes move it toward 150 tok/s in agent sessions?

**Setup.** tt-models 96cd32 (round 3), then 26eb6c (router top-k), 59e472 (drafter projection), 7d469f (drafter row pick); N300d, checkpoint e45bb9. Device timing from `tt-scope tracy` ops reports and kernel zones (`DeviceZoneScopedN`, added for the capture only). An op's firmware window includes its wait for the go signal while the op before it runs, so the chain below uses kernel start and end times: programs run back to back with about 0.7 µs between them. The step benchmark is `step_timeline.py` at 3K tokens of random context, 1 lane, 3 drafts.

**Result.** A step at 3K took 27.3 ms on the host clock: the target graph 21 ms (19.7 ms on the device for 4 rows, 14.4 ms for 1 row), the three drafts 4.7 ms (1.84, 1.2 and 1.2 ms on the device), and about 1.5 ms of host time between graphs. One Gated DeltaNet layer of the target at 4 rows (about 400 µs):

| Program                                  | 1 row | 4 rows |
| ---------------------------------------- | ----: | -----: |
| hyper-connection mix (attention side)    | 36 µs |  45 µs |
| `in_proj`                                | 30 µs |  31 µs |
| GDN                                      | 65 µs |  67 µs |
| `out_proj` with chip exchange            | 10 µs |  20 µs |
| hyper-connection mix (MoE side)          | 34 µs |  40 µs |
| router                                   | 41 µs |  43 µs |
| routed experts (DRAM reads of their own) | 65 µs | 150 µs |

The step also spends about 0.9 ms on the PLE block's 50 small TTNN ops, 150 µs switching between the three traces, and 1.3 ms on the LM head.

Bounds per chip at 4 rows: a layer reads about 26 MB of dense weights through the prefetcher (both hyper-connection mixes 8.8 MB, `in_proj` 13 MB, `out_proj` 4.4 MB) and about 22 MB of experts (about 25 distinct experts of 0.88 MB). At 250 GB/s that is about 190 µs per layer against 400 µs measured, so a layer runs at about 120 GB/s. The experts read at 147 GB/s, with a fixed cost of about 29 µs and 217 GB/s for each further expert. Kernel zones show where the rest goes:

- A hyper-connection mix waits about 14 µs for its norm round trip through the reducer core, then about 21 µs for its second weight block from the prefetcher's ring. A ring of 26 slots instead of 20 gave no gain (26.45 vs 26.40 ms), 32 slots do not fit in L1, and letting the prefetcher stream during the experts gave none either.
- The router reads its weights on 9 cores in about 20 µs, then ranks 256 logits per token in 8.7 µs and spent 11 µs on soft-float softmax math on a data-movement RISC-V.
- The drafter spent 420 µs per draft on TTNN ops before its layer: a stream norm in 8 ops, a 205 µs matmul and layout changes.

Changes, each with the same tokens unless noted:

| Change | Step at 3K | Drafts |
| --- | --: | --: |
| Round 3 | 27.3 ms | 4.70 ms |
| Router top-k softmax and shared gate in fixed point, rounded to bf16 once | 27.1 ms |  |
| Drafter `fc_hidden` as one matmul of 4 × 32 rows: as a batch of 4 streams, TTNN read the weight 4 times (205 → 94 µs) | 26.8 ms | 4.36 ms |
| First draft picks each lane's row before its final mix and draft head (new hub kernel `pick_rows`) | 26.45 ms | 4.03 ms |

The fixed-point weights match the float path in all but 20 of 1.8M host test cases, which differ by one bf16 ulp; the float path rounded twice. On random context the greedy text then splits at a near-tie, so the token hash changed (-5201058569349256204, 58 steps instead of 54). Teacher-forced KL at width 4 with a BFP8 cache is 0.06482 against 0.06468 nats before, with the same top-1 agreement (0.890). With 4 lanes, `qwen4_lanes.py` gives the same tokens batched as alone. Host tests (14) and device tests (11) pass.

Replays on the one-lane server (`just serve-qwen4 3 1`) split from round 3 at near-ties, so their output lengths differ and only the rates compare:

| Replay  | Output tokens (round 3) |   TTFT | Decode tok/s (round 3) | Overall tok/s |
| ------- | ----------------------: | -----: | ---------------------: | ------------: |
| fix-bug |           4,531 (3,801) | 15.5 s |          104.7 (104.7) |          77.3 |
| explain |             1,827 (855) |  8.2 s |          116.1 (115.8) |          76.4 |

The drafts kept 2.97 tokens per step in these replays, against 3.03 over the round-3 replays, so the 3% shorter step does not show in the decode rate here.

What 150 tok/s needs: at about 3 tokens per step, a step of 20 ms instead of 26.4 ms. No single item is large enough. The candidates, from the profile:

- Fewer program boundaries per layer: router into the MoE-side hyper-connection mix (about 1 ms per step), a fused PLE block (about 0.6 ms), a fused drafter input (about 1 ms).
- Fewer DRAM bytes: the hyper-connection weights are 8.8 MB per layer in BFP8 and wait on the prefetcher; BFP4 would halve them, but needs a quality study.
- The experts' fixed 29 µs per layer (1.2 ms per step).

Rejected: a larger prefetcher ring, experts that do not pause the prefetcher (both no gain), and chaining drafts on the device, because the drafter's token embeddings come from the host's table and a device copy would cost about 1 GB of DRAM.

Code size: vulture finds almost no dead code in `src/` (removed here: `step_rows` and an unused matmul config). Most of the Qwen4 code is two implementations of each block, custom programs for steps of up to 32 rows and TTNN ops for prefill passes. A 50% cut would mean one implementation for both, which the current kernels do not support.

**Decision.** Kept all three changes. The step is 3% shorter; decode stays near 105 to 116 tok/s in agent sessions. The next work is structural: merge the router and the PLE block into the programs around them, and study BFP4 hyper-connection weights.

**Data.** [`2026-12-09-qwen4-decode-bounds/`](2026-12-09-qwen4-decode-bounds/): the replays.

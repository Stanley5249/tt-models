# Feed-forward fusion and prefetch attempts for single-user decode

**Question.** The [decode profile](2026-12-01-gemma4-decode-profile.md) found the dense MLP's 41 us and its exchange and norm round serial before the DRAM-bound experts in every layer. Does folding the MLP's exchange and norm into the experts' program, or giving the prefetcher more room, bring the 1-user step toward 8.33 ms (120 tok/s)?

**Setup.** 2026-12-01, N300d, CPU governor `performance`, baseline `d77cca6`. Every speed figure is the mean chained greedy step of `scripts/bench/decode.py --batches 1 4 16 --steps 300` from runs alternating with the baseline on the same day; repeated baseline runs spread 9.89-10.07 ms at batch 1. Profiles as in the decode profile, with temporary `DeviceZoneScopedN` zones in `ff_reader.cpp`, `ff_writer.cpp` and the gateway kernels.

**Result.** No attempt beat the baseline.

_1. MLP partial exchanged by the experts' program_ (`merged-mlp-exchange.patch`, applies to `d77cca6`). The MLP program keeps its fp32 partial in an L1 page per core instead of exchanging it and running its norm round. The experts' program sends that partial in an early exchange phase (the gateways take a phase count), its own at the end, and its first norm round sends both sums of squares, so the hub returns both inverses together (tail kind `EXPERTS_MLP`). The MLP output is normalized to bf16 as before. The patch is not bit-exact as written, though: `CB_MLP` is missing from the compute kernel's full-width fp32 unpack list (`fp32_cbs` in `feed_forward.py`), so the MLP partial can lose bits before the fp32 add. It needs that fix and a bitwise check of the MLP output before any reuse. The attempt overlaps only the MLP's exchange with the expert reads; the MLP's compute still runs first.

| Version                          | Batch 1, ms |
| -------------------------------- | ----------: |
| Baseline, `KERNEL_CONFIG` 172 KB | 10.00-10.07 |
| Attempt 1, 172 KB                | 10.67-10.79 |
| Baseline, 220 KB                 |  9.95-10.00 |
| Attempt 1, 220 KB                | 10.01-10.04 |

At 172 KB the experts' program started about 52 us after the MLP ended in every layer: its larger kernels no longer fit next to the others in the kernel-config L1, so the dispatcher waited to resend them. At 220 KB the gap is gone, but batch 4 then fails with a circular-buffer clash in both versions. With 220 KB a layer took 259 us against 264 us. The experts' exchange ended when it did before, because the MLP's phase travelled during the expert reads. The two-sum round cost 3 us more than the old first round. But the MLP still ended 30 us after the O projection, because its ring feed waited for prefetched weights, and the experts then claimed DRAM earlier, which left the prefetcher less time for the next layer's QKV.

Removing the experts' DRAM claim, so the prefetcher keeps reading during the expert reads, made the baseline 10.60 ms and attempt 1 10.72 ms.

_2. Prefetcher knobs on the baseline._ Reads in flight per bank (`DEPTH` in `prefetch_reader.cpp`) 2, 3, 4, 6: 9.89, 10.13, 10.03, 10.13 ms. Ring slots (`RING_SLOTS`) 20, 23, 26: 10.06, 10.01, 9.94 ms at batch 1; 23 and 26 do not fit L1 at batch 4, and 30 does not fit at batch 1. A second run of 20 against 26 gave 10.04 against 10.00 ms.

_3. Three workers per DRAM bank_ instead of two (the route annealer generalized; a separate weight cache, because the expert down blocks depend on the worker count). With 6 layers: 4.07 against 3.65 ms at batch 1, 4.96 against 4.41 at batch 4, 7.44 against 7.15 at batch 16. More workers add coordination without adding DRAM bandwidth.

**Decision.** Keep `d77cca6`; the 1-user step stays at about 10.0 ms (100 tok/s). Exact greedy, the KV layout and 16-user serving are unchanged from the [integration](2026-11-29-gemma4-integration.md) checks. The attempts show the step is bound by how the prefetch ring and the experts share DRAM, not by the latency stages alone. The ring holds about one layer's QKV (12.5 MB per chip), the prefetcher pauses while the experts read, so removing latency before the experts only moves the wait to the next layer's QKV. Removing the claim everywhere says nothing about selective overlap, so the next step is to measure per bank, in one baseline trace, the time the prefetcher is blocked by the claim, by a full ring, and the time consumers wait for slots. The candidate change after that (suggested in review by Sol 6.2) is to start the expert reads while the MLP still computes, letting each bank finish its outstanding MLP slots before the claim; it could save 30-40 us per layer, 0.9-1.2 ms per step, which still leaves 8.33 ms out of reach by itself.

**Data.** `2026-12-01-gemma4-ff-fusion/merged-mlp-exchange.patch`: attempt 1, including `KERNEL_CONFIG = 220 * 1024`.

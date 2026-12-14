# Why each chip kept a full MLP for Gemma 4 prefill

Reductions took about 30% of a 1024-token pass. Replicating the dense MLP removed one of [three reductions per layer](2026-12-05-gemma4-prefill-reduce.md). The change also simplified the code. We kept it because passes of 1024 tokens or more ran 4 to 5% faster without reducing KV capacity.

2026-12-05, N300d, `feat/gemma4-accuracy`, with the CPU governor reported as `powersave` and EPP `performance`, as in the other 2026-12-05 records. 3a6015 changes `moe.py` only: the prefill copies `mlp_gate_up_full` and `mlp_down_full` are replicated instead of split by the intermediate dimension, and prefill no longer reduces the MLP output. Decode keeps its split MLP stream. Prefill time is the minimum of 5 runs, alternating base and replica twice on an idle host:

    pixi run python scripts/bench/prefill.py --lens 128 256 1024 2048 4096 --repeat 5

Accuracy uses the BOS protocol of the [accuracy protocol record](2026-12-05-gemma4-accuracy-protocol.md) with seeds 0-2. DRAM uses `scripts/profile/memory_report.py --users 16 --context 4096 --prefill 4096`.

## Prefill time

Prefill time, two alternated rounds each:

| Tokens | Base (ms)   | Replica (ms) | Change |
| -----: | ----------- | ------------ | -----: |
|    128 | 94 / 91     | 92 / 91      |    -1% |
|    256 | 127 / 128   | 123 / 122    |    -4% |
|   1024 | 351 / 351   | 335 / 334    |  -4.7% |
|   2048 | 718 / 718   | 688 / 686    |  -4.3% |
|   4096 | 1529 / 1530 | 1465 / 1466  |  -4.2% |

## Compute, accuracy and memory costs

The reduction cost about 34 ms per 1024 tokens. The replicated MLP does twice the matmul work per chip, so the net saving is 16 ms.

Device KL is 0.152 (0.143/0.166/0.148) with the replica and 0.148 (0.148/0.147/0.150) without, inside the seed spread.

The extra MLP half takes about 0.28 GiB per chip, and the weights now use 9.35 GiB of 11.87 ([memory.txt](2026-12-05-gemma4-prefill-mlp-replica/memory.txt)). With a 2.0 GiB KV cache, decode traces up to 16 rows and a 4096-token prefill, the largest free block is still 0.44 GiB. The served pool kept its size: both serving configurations in the mixed steps record logged the same 3,084 KV blocks (201,709 tokens). Serving results are in the [mixed steps record](2026-12-05-gemma4-mixed-steps.md).

[Saved results](2026-12-05-gemma4-prefill-mlp-replica/): `prefill-{base,replica}-r{1,2}.txt` and [memory.txt](2026-12-05-gemma4-prefill-mlp-replica/memory.txt).

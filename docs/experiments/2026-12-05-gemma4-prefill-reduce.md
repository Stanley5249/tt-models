# Why faster transfers alone could not fix Gemma 4 prefill pauses

A 1024-token pass delayed every running stream by about 350 ms in the [backend benchmark](2026-12-05-vllm-tenstorrent-backend.md). Reductions took about 30% of the pass. Neither transfer kernel showed a measurable gain.

2026-12-05, N300d, `feat/gemma4-accuracy` at 5e8de4. Device profile by tt-scope 85cf8b (`python -m tt_scope.script scripts/profile/workload.py --prompt-len 1024 --decode-steps 1`, and `--prompt-len 256`). Pass times by `scripts/bench/prefill.py`. The reduction alone by `scripts/bench/pair_reduce.py` (`git show 89d10a:scripts/bench/pair_reduce.py`), which times `pair_reduce` on random `[1, 1, rows, 2816]` halves and compares every output bit with the unchanged kernel's.

## Time on the device

The device is busy for the whole pass. At 256 tokens the 126 ms span has 3.8 ms of gaps, and at 1024 tokens the 349 ms span has 2.9 ms, so host dispatch and Metal Trace are not levers. Device time of the 1024-token pass on chip 1:

| Op                           |    ms |
| ---------------------------- | ----: |
| Routed experts               | 110.7 |
| `pair_reduce` (540 programs) | 102.6 |
| Matmul                       |  32.0 |
| LayerNorm                    |  23.7 |
| Binary                       |  21.7 |
| SDPA                         |  14.1 |
| `layer_sum`                  |   9.3 |

## Testing the transfers between chips

Each layer reduces three `[T, 2816]` tensors (attention output, dense MLP and experts), and a program covers at most 512 tiles, so 1024 tokens take 30 x 3 x 6 programs of about 190 us. The 90 reductions move 5.8 MB each in 102.6 ms, about 5.1 GB/s per direction over one Ethernet link. `pair_reduce.py`, median of 10 runs, wall time including dispatch:

| Variant                                    |  64 rows | 1024 rows | GB/s at 1024 |
| ------------------------------------------ | -------: | --------: | -----------: |
| Current kernel, run 1                      | 0.254 ms |  1.265 ms |         4.56 |
| Current kernel, run 2                      | 0.220 ms |  1.349 ms |         4.27 |
| Sender sends a turn of 8 packets per flush | 0.219 ms |  1.211 ms |         4.76 |
| 16 adders, so half as many programs        | 0.301 ms |  1.269 ms |         4.55 |

All outputs equal the current kernel's bit for bit. Two runs of the same kernel differ by 7%, so neither change is measurable. Neither twice the adders and half the programs nor a batched flush gave a clear gain. That fits a limit in the one fabric link, but these runs do not isolate it. Packets cannot grow past 3 tiles on Wormhole (7,616 B payload), and the current kernel's buffers assume 2.

## What to change instead

No change. Both kernel variants were dropped. What remains would each change the design, so they are left for a separate decision:

- Send half the reduction over the second Ethernet link, which today carries the remote chip's dispatch traffic. At best this halves the 103 ms.
- Run the dense MLP on both chips instead of splitting it, which removes one of the three reductions (about 34 ms per 1024 tokens, less the extra MLP compute) but holds its weights twice, an estimated 0.3 GB extra per chip. The [replica test](2026-12-05-gemma4-prefill-mlp-replica.md) later found that the KV pool could keep its size.
- Shorten the gaps at the scheduler instead, with a smaller prefill budget or decode steps between prefill chunks. A 512-token budget cost 24% throughput in the [frontend record](2026-12-05-gemma4-serving-frontend.md), consistent with a fixed cost of about 55 ms per pass. The [threshold sweep](2026-12-05-gemma4-mixed-steps.md) tested a per-request limit.

[Saved results](2026-12-05-gemma4-prefill-reduce/): [batched-sender.patch](2026-12-05-gemma4-prefill-reduce/batched-sender.patch) (the dropped sender) and [segments.csv](2026-12-05-gemma4-prefill-reduce/segments.csv), the busy and idle time of the 1024-token capture. The op totals come from that capture's `ops_perf_results.csv`, which is not kept (23 MB).

# Gemma 4 greedy serving at one to 16 users

The [integration test](2026-11-29-gemma4-integration.md) used sampling at 16 users. We reran every load with greedy decoding so the per-user latency and total throughput could be compared directly.

2026-12-01, N300d, `feat/gemma4-integration` at `2f27c5d` (the backend code of `1017069`), `just serve-gemma4`, then:

    pixi run python scripts/serve/bench_tis.py latest-1201 c1-128-128-n8 c4-128-128-n32 c8-128-128-n64 c16-128-128-n64

Each point has one discarded warm-up and three measured runs with seeds 0 to 2.

Mean of the three runs:

| Users |     TPOT | Tokens/s per user | Output tok/s |   TTFT | p99 gap between tokens |
| ----: | -------: | ----------------: | -----------: | -----: | ---------------------: |
|     1 |  9.78 ms |             102.3 |         93.9 | 121 ms |                  29 ms |
|     4 | 14.82 ms |              67.5 |        237.7 | 271 ms |                  45 ms |
|     8 | 19.63 ms |              50.9 |        350.6 | 427 ms |                  61 ms |
|    16 | 32.47 ms |              30.8 |        411.6 | 846 ms |                 136 ms |

Tokens/s per user is 1000 / mean TPOT. Aggregate throughput includes prefill. The runs of a point differed by less than 1% in TPOT, and no request failed. The 1-user point repeats the integration's 9.78 ms. At 16 users, greedy decoding gives 411.6 tok/s against 372.6 tok/s with sampling in the integration record.

[Saved results](2026-12-01-gemma4-serving/serving.json): TPOT, TTFT, output throughput, p99 gap and failures per run, as in the integration's [serving.json](2026-11-29-gemma4-integration/serving.json).

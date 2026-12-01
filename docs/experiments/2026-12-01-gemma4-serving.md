# Greedy serving of the integrated Gemma 4 backend at 1 to 16 users

**Question.** What do 1, 4, 8 and 16 users get from the latest backend when every request decodes greedily? The [integration](2026-11-29-gemma4-integration.md) measured 16 users only with the checkpoint's sampling, which is harder to compare with the greedy 1-user point.

**Setup.** 2026-12-01, N300d, `feat/gemma4-integration` at `2f27c5d` (the backend code of `1017069`), `just serve-gemma4`, then:

    pixi run python scripts/serve/bench_tis.py latest-1201 c1-128-128-n8 c4-128-128-n32 c8-128-128-n64 c16-128-128-n64

Each point has one discarded warm-up and three measured runs with seeds 0 to 2.

**Result.** Mean of the three runs:

| Users |     TPOT | Tokens/s per user | Output tok/s |   TTFT | p99 gap between tokens |
| ----: | -------: | ----------------: | -----------: | -----: | ---------------------: |
|     1 |  9.78 ms |             102.3 |         93.9 | 121 ms |                  29 ms |
|     4 | 14.82 ms |              67.5 |        237.7 | 271 ms |                  45 ms |
|     8 | 19.63 ms |              50.9 |        350.6 | 427 ms |                  61 ms |
|    16 | 32.47 ms |              30.8 |        411.6 | 846 ms |                 136 ms |

Tokens/s per user is 1000 / mean TPOT. The runs of a point differed by less than 1% in TPOT, and no request failed. The 1-user point repeats the integration's 9.78 ms. At 16 users, greedy decoding gives 411.6 tok/s against 372.6 tok/s with sampling in the integration record.

**Decision.** These greedy points are the current serving numbers of the backend.

**Data.** `2026-12-01-gemma4-serving/serving.json`: TPOT, TTFT, output throughput, p99 gap and failures per run, as in the integration's `serving.json`. The raw client files stay in `artifacts/serve/latest-1201/` (not tracked), because they hold the generated texts.

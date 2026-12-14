# How often to resume decode during an 8K prefill

We let the running stream decode once after each 2,048-token chunk. This halved its longest pause with little change in the new request's time to first token.

`1941c2f`. An 8,192-token prompt arrives during a running stream (`scripts/serve_check.py arrival` plus server logs with `GEMMA4_TIMING=1`), steady state, 3 runs each.

| Chunk, prefill steps per decode step | Longest stream gap | 8K TTFT |
| ------------------------------------ | -----------------: | ------: |
| 2,048, 2 (plugin default)            |             3.38 s |  6.53 s |
| 2,048, 1                             |             1.72 s |  6.56 s |
| 1,024, 1                             |             1.00 s |  7.18 s |

Before chunked prefill the same arrival held the stream for 5.66 s.

We set `decode_interleave_prefill_steps: 1` in `serve-gemma4`. 1,024-token chunks would cut the gap further at 10% more TTFT.

See the measurements in [1941c2f](https://github.com/Stanley5249/tt-models/commit/1941c2f63aeb06537a027451f98cec33778759ed).

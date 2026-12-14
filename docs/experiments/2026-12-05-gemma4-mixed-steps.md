# How shorter Gemma 4 prefill chunks affected other streams

A scheduler step processes up to 1,024 prompt tokens (about 335 ms) before advancing decode. With four agent clients, [pauses reached 0.5 to 0.9 s](2026-12-05-gemma4-prefill-reduce.md). A smaller per-request threshold shortened the worst pauses at the cost of throughput.

2026-12-05, N300d, `feat/gemma4-accuracy` with the Python frontend and `just serve-gemma4` (1,024-token step budget). Four configurations, each served fresh:

| Label | Prefill MLP | Extra flag |
| --- | --- | --- |
| `norep` | split, as before | - |
| `rep` | [replicated](2026-12-05-gemma4-prefill-mlp-replica.md) | - |
| `rep-thr256` | replicated | `--long-prefill-token-threshold 256` |
| `rep-thr512` | replicated | `--long-prefill-token-threshold 512` |

## How the per-request threshold works

Upstream's threshold caps each request's prefill chunk while more than one request is waiting or running, so a lone request still prefills 1,024 tokens per step. vllm-tenstorrent's `check_config` already accepts any threshold from one KV grid (128 tokens) up, so no code changed. vllm-tenstorrent's `scripts/bench_agentic.py` ran once with `--clients 1 --conversations 4` and three times with `--clients 4 --conversations 8`, all with seed 0: 8 turns, a 4,096-token system prompt, 128-1,024-token messages and 128 output tokens at temperature 0. In every configuration the first four-client run took about 58.5 s and the next two about 70 s, so runs are compared by position. The runs went `rep`, `rep-thr256`, `rep-thr512`, `norep`, on an otherwise idle host with the governor reported as `powersave` and EPP `performance`.

Four clients, mean of three runs, 8,128 gaps per run:

| Label | Output tok/s | TTFT (s) | TPOT (ms) | Gaps over 100 ms | Over 250 ms | p99.9 gap (ms) | Run max (ms) |
| --- | --: | --: | --: | --: | --: | --: | --: |
| `norep` | 123.3 | 1.468 | 20.1 | 59 | 50 | 595 | 768 |
| `rep` | 124.6 | 1.278 | 21.2 | 83 | 71 | 567 | 697 |
| `rep-thr256` | 114.0 | 1.593 | 21.8 | 150 | 65 | 438 | 539 |
| `rep-thr512` | 123.4 | 1.309 | 21.3 | 112 | 84 | 557 | 666 |

Per run, TTFT was 0.91/1.31/1.61 s for `rep` against 1.09/1.61/1.70 s for `norep`, and gaps over 100 ms were 64/111/73 against 38/75/63. One client was the same in all four: 66.3-67.1 s wall time, TTFT 0.62-0.64 s, TPOT 10.8 ms and no gap over 100 ms.

On this workload a threshold of 256 lowers the p99.9 pause and the mean of the run maxima by about 23%, but costs 8.5% throughput and 25% TTFT, and pauses over 100 ms rise from 83 to 150 per run. The cap is per request, so several prefilling requests can still fill one step, and the worst pauses stay near 0.5 s. A threshold of 512 changes nothing outside the run-to-run spread. The replicated MLP keeps throughput and lowers TTFT by 13%. Its long pauses are slightly shorter, but they come more often, within an overlapping spread.

## Checking the final build without a threshold

The final build (3a6015, no threshold) passed `just test -m device`, `greedy_check.py --steps 100` and `serve_check.py`. Its `bench_tis.py` points, mean of three runs, against the HiFi3 build of the [numerics record](2026-12-05-gemma4-numerics.md):

| Point                      | TTFT (ms)     | TPOT (ms)   | Output tok/s  |
| -------------------------- | ------------- | ----------- | ------------- |
| `c1-128-128-n8`            | 146.5 (150.2) | 9.5 (9.5)   | 94.2 (94.0)   |
| `c16-128-128-n64`          | 1,190 (1,264) | 28.5 (28.5) | 425.2 (417.8) |
| `c16-1024-256-n32-sampled` | 3,562 (3,708) | 46.8 (47.2) | 262.2 (257.9) |
| `c1-2048-128-n4`           | 724           | 10.1        | 63.5          |

## Alternatives we did not implement

- Decode rows inside the prefill pass would save only the decode step (10-28 ms), need a third attention path, and make a request's tokens depend on what else the server runs. That would break `serve_check.py`'s check that a request's tokens do not depend on other requests.
- `--prefill-schedule-interval` only adds decode-only steps between prefill steps. Steps that carry prefill are just as long.
- Overlapping prefill and decode on two command queues or sub-devices would hide the pauses, but it needs both programs to share the cores and the KV cache safely, which is a separate project.
- Sending half of each reduction over the second Ethernet link is left from the [prefill reduce record](2026-12-05-gemma4-prefill-reduce.md).

## What we kept

The serving recipe keeps the 1,024-token budget with no threshold, and the replicated prefill MLP is kept. Upstream's threshold works with vllm-tenstorrent as is, and `--long-prefill-token-threshold 256` is the documented option for a deployment that prefers shorter worst-case pauses to throughput. The threshold sweep did not find shorter pauses without a throughput cost; overlapping prefill and decode is the untested option listed above.

[Saved results](2026-12-05-gemma4-mixed-steps/): [agentic.json](2026-12-05-gemma4-mixed-steps/agentic.json) with the summary of every run, and [bench_tis.json](2026-12-05-gemma4-mixed-steps/bench_tis.json) with the serving points of the final build.

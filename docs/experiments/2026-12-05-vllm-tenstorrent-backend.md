# Replacing the Gemma 4 vLLM plugin

We replaced the plugin with vllm-tenstorrent after the serving results matched within run variation. This test used upstream vLLM and the Rust frontend. The [frontend comparison](2026-12-05-gemma4-serving-frontend.md) later favored Python. For sampled requests, use the corrected `new-fixed` run. A warmup bug affected the earlier sampled measurement.

2026-12-05, N300d, CPU governor `powersave` for every run, nothing else running on the host.

- Old: the plugin backend of f6af3ab, Python frontend, `just serve-gemma4`.
- New: `feat/vllm-tenstorrent` at bd7fb67 with vllm-tenstorrent at 0f60ccd and vLLM d865a269, Rust frontend, `just serve-gemma4`.
- `new-rs` is the same new backend before its grid scheduler (vllm-tenstorrent ed5ffa6), kept to show the TTFT regression and its fix.

Both servers use 64-token blocks, 16 sequences, a 32K context and a 1024-token step budget. `new-rs` had a 1040-token budget, so its fix changed the scheduler and the budget together. The client is the worktree's `vllm bench serve` for both:

    pixi run python scripts/serve/bench_tis.py <label> c1-128-128-n8 c4-128-128-n32 c8-128-128-n64 c16-128-128-n64 c1-2048-128-n4 c16-1024-256-n32-sampled

Each point has one discarded warm-up and three measured runs with seeds 0 to 2. The agentic benchmark is vllm-tenstorrent's `scripts/bench_agentic.py`: a shared 4096-token system prompt, 8 turns of 128 to 1024 user tokens and 128 output tokens, about 8K prompt tokens per request on average, greedy. It ran with `--clients 1 --conversations 4`, then `--clients 4 --conversations 8` three times on the same server.

## Serving with the old and new backends

Serving points, mean of three runs:

| Point | TTFT old | TTFT new | TPOT old | TPOT new | p99 gap old | p99 gap new | tok/s old | tok/s new |
| --- | --: | --: | --: | --: | --: | --: | --: | --: |
| c1-128 | 149 ms | 148 ms | 9.6 ms | 9.6 ms | 29.3 ms | 17.2 ms | 93.9 | 94.0 |
| c1-2048 | 757 ms | 752 ms | 10.2 ms | 10.2 ms | 31.3 ms | 21.0 ms | 62.2 | 62.3 |
| c4-128 | 361 ms | 359 ms | 14.1 ms | 14.2 ms | 44.5 ms | 29.1 ms | 237.7 | 237.3 |
| c8-128 | 518 ms | 520 ms | 18.9 ms | 18.9 ms | 60.5 ms | 39.3 ms | 350.6 | 350.6 |
| c16-128 | 1284 ms | 1291 ms | 28.7 ms | 28.7 ms | 92.8 ms | 60.4 ms | 414.8 | 414.1 |
| c16-1024-256 sampled | 3687 ms | 3731 ms | 49.4 ms | 48.1 ms | 421 ms | 381 ms | 249.6 | 254.7 |

No request failed. The range of three runs, max minus min over the mean, was under 2% in every cell except TTFT at c4-128 (3.0% old, 3.9% new) and c16-128 (3.1% old, 4.2% new) and the new p99 gap at c1-128 (41%) and c4-128 (3.5%), so TTFT differences under about 4% are not resolved. Before the grid scheduler, `new-rs` had 3-8% worse TTFT at c1-128, c1-2048 and c16-128 and 26% worse at c16-1024-256 (4631 ms). A `GEMMA4_TIMING=1` profile showed its steps taking 1040 tokens in two prefill passes, with chunks that started off the 128-token KV grid. The p99 gap is about a third lower on the new backend at every greedy point; the cause was not investigated.

## Agent sessions and cache capacity

Agentic, TTFT over all turns and TPOT:

| Run                                   | TTFT old | TTFT new | TPOT old | TPOT new |
| ------------------------------------- | -------: | -------: | -------: | -------: |
| 1 client (old: two runs, equal)       |  0.646 s |  0.634 s |  10.9 ms |  10.9 ms |
| 4 clients, 1st after the 1-client run |  0.850 s |  0.889 s |  21.4 ms |  22.2 ms |
| 4 clients, 2nd                        |  1.333 s |  1.134 s |  23.5 ms |  25.1 ms |
| 4 clients, 3rd                        |  1.250 s |  1.282 s |  24.1 ms |  23.8 ms |

At 4 clients the TTFT of one server's runs ranges by 57% of the lowest run on the old backend (4 runs with `old-py`) and 44% on the new one, with a prefix cache hit rate of about 90% in the logs of both. They differ in how many gaps between streamed tokens exceed 100 ms: 74 to 126 on the old backend and 99 to 148 on the new one, out of 8128. The client does not see which server step caused a gap; a decode waiting behind a prefill step is consistent with their 300 to 700 ms length. The p99 gap lands on such a gap or just below it, so it jumps between 20 ms and 460 ms and is not a useful 4-client metric here. These runs do not resolve a backend difference at 4 clients. The old backend's baseline run earlier that day (`old-py`, 0.870 s) matches its first run here.

The new KV pool is 3084 blocks against 3101 (0.5% fewer tokens). vLLM plans the shared buffers itself now, and the difference was not investigated.

## Why we repeated the sampled run

`serve_check.py` on the final code (vllm-tenstorrent 3bfd91e) failed `seeded_concurrent`: seeded requests among others matched their solo runs for only 2 to 7 of 48 tokens. Two identical requests with `top_k=1` drew tokens that greedy decoding did not, on every multi-row decode step, while one row and every GREEDY step were right. The old plugin passed the same probes on the same device.

The new adapter compiled and captured each decode batch size in turn; the old plugin ran every batch size's programs first and captured afterwards. With that order (830d604) every row matches greedy at 1 to 16 concurrent requests, and `serve_check.py` passes everything but `tool_choice`. Why the earlier order breaks the multi-row SAMPLE traces was not investigated. An earlier `serve_check.py` run on this branch passed `seeded_concurrent`; which code it ran is not recorded.

The serving numbers above, except `new-fixed`, ran with the broken warmup. Greedy points draw no sample, so only the sampled point is affected; rerun on 830d604 (`new-fixed`) it gave TTFT 3702 ms, TPOT 47.2 ms, p99 gap 380 ms and 258.6 tok/s, against 3687 ms, 49.4 ms, 421 ms and 249.6 tok/s on the old plugin.

We kept the change. The new backend matches the old one at every serving point and in the 1-client agentic run, and the 4-client agentic runs show no difference larger than their run-to-run noise. The old plugin is removed on this branch.

[Saved results](2026-12-05-vllm-tenstorrent-backend/results.json): per-run TTFT, TPOT, p99 gap, throughput and failures for `old-py`, `new-rs`, `new-grid2` and `new-fixed`, and every agentic run's summary with its count of gaps over 100 ms. It leaves out the `new-grid` attempts, whose host ran tests during the benchmark.

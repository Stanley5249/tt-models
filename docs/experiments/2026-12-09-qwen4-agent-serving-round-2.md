# Qwen4 agent serving, round 2: prefill, snapshots and async MTP

**Question.** After the [first agent serving round](2026-12-09-qwen4-agentic-serving.md), one Pi session decoded at about 100 tok/s and spent 15% to 50% of its wall time waiting for the first token. Where do the decode step and the prefill passes spend their time now, does async scheduling help MTP, and does the server handle Pi's default sampled requests and a full context window?

**Setup.** tt-models 1b82db (batched sparse prefill SDPA), e849a2 (RoPE table), 74fa1f (host snapshots without waiting), 3e964f (no spare device snapshots, 32K multi-lane requests), f542e4 (pin); vllm-tenstorrent 09ac20 (async MTP); N300d, checkpoint e45bb9. Device timings use synchronized wall time on a fake context of random tokens. Pi ran without the greedy proxy, so its requests used the checkpoint's sampling (temperature 1, top-k 20, top-p 0.95).

    just serve-qwen4 3 1 --additional-config.tenstorrent.timing true
    pixi run python scripts/serve/replay.py scripts/serve/sessions/pi-feature.jsonl.gz

**Result.** A 2048-token prefill pass at 32K tokens took 5.07 s. The masked SDPA took 2.46 s of it: the score buffer limited each SDPA call to 64 rows, so 8 heads made 8 work units on 48 cores. Masks of several score chunks now fill one SDPA of whole core rounds (384 rows with 64-row q chunks), and `select` gives each core a row. The pass takes 3.14 s, and the logits are bit-identical (mean KL 0.035875 against BF16 at prefill 5000, before and after).

| Section of the 2048-token pass at 32K |  Before |  After |
| ------------------------------------- | ------: | -----: |
| Masked SDPA                           | 2457 ms | 469 ms |
| `select`                              |  873 ms | 853 ms |
| Score matmul                          |  288 ms | 279 ms |
| `mask`                                |  273 ms | 264 ms |
| MoE, all layers                       |  351 ms | 350 ms |
| GDN, all layers                       |  263 ms | 263 ms |

`select` now runs one row per core at about 2 ms a row, bound by its scalar radix select. Every pass also has a fixed cost: 177 ms for 128 rows at 1K tokens, 216 ms at 8K and 242 ms at 16K. The host dispatches 5051 ttnn ops per pass at about 42 µs each, and the device waits for it. Caching kernel paths saved CPU time but not wall time.

The decode step at 3K tokens takes 21.9 ms for the target (19.4 ms dense), 2.1 ms for the first draft and 1.4 ms for each chained draft, 26.8 ms on the device out of 28.9 ms. A target step of one lane takes 14.3, 16.2, 19.5 and 25.5 ms for 1, 2, 4 and 8 rows. Looking up RoPE rows in a table instead of computing them cut the host time of a step by 0.35 ms. The rest of the host time is 44 small writes and 4 blocking reads per step.

Async MTP works: vLLM sends placeholder drafts, and the runner verifies the model's own drafts and skips a request that a stop token already finished. It does not help on this backend, because the step runs inside the engine thread and the host time between steps is 0.3 ms with or without it. The fix-bug replay produced the same output lengths for all 24 requests:

| fix-bug replay | Overall tok/s | TTFT total | Decode tok/s |
| -------------- | ------------: | ---------: | -----------: |
| sync           |          70.2 |     17.1 s |        101.8 |
| async          |          70.1 |     17.9 s |        103.9 |

Async streams the first token one step later, which moves 0.8 s from decode to TTFT.

A host snapshot now reads the state in command-queue order and reuses the buffers of a dropped snapshot: saving takes 1.2 ms instead of 42 ms, and greedy decode after the restore matched the reference for 64 of 64 tokens. The device keeps only each lane's block-boundary mark, so a four-lane server gets 514 MiB of KV (72,832 tokens) instead of 337 MiB, and takes requests up to 32K tokens. One lane keeps 944 MiB (133,952 tokens). On four lanes, the arrival, cancel, prefix and seeded checks of `serve_check.py` passed. The isolation check failed its 16-token bound: some requests diverged from their solo run at tokens 2 to 15. Four copies of such a prompt at once all matched the solo run for 48 tokens, and both rounds diverged the same way. So the cause is the rounding of different step widths when a lane's prompt tail shares a step with decode rows, not leakage between requests.

Final replays (sync, all changes):

| Replay  | Requests | Output tokens | TTFT total | Decode tok/s | Overall tok/s | First round |
| ------- | -------: | ------------: | ---------: | -----------: | ------------: | ----------: |
| fix-bug |       24 |         3,801 |     16.4 s |        101.8 |          71.0 |        70.3 |
| feature |       46 |        39,095 |     41.5 s |         96.7 |          87.8 |        83.3 |
| explain |        7 |           855 |      7.6 s |        112.3 |          56.5 |        53.4 |

Live Pi with sampled requests, adding a table format to tabulate; the task passed its test suite both times:

| Pi context window | Requests | Largest prompt | Output tokens | Mean TTFT | Decode tok/s | Overall tok/s |
| --- | --: | --: | --: | --: | --: | --: |
| 40K | 21 | 16,370 | 4,873 | 0.95 s | 103.1 | 72.4 |
| 28K | 28 | 22,297 | 8,743 | 0.83 s | 103.1 | 80.8 |

Neither run compacted, because Pi keeps the last 20K tokens by default. A third run used the 28K window with `reserveTokens` 16384 and `keepRecentTokens` 6000, so Pi compacted at about 12K tokens. It passed the same tests in 33 requests. Eight of them were summaries: they wrote 29,520 of the 39,450 output tokens (including thinking) and took 286 s of the 466 s. After each compaction, the first request re-read a new 10K to 14K prompt with a TTFT of 8 to 12 s, and the next appends took 0.3 to 0.5 s again. So compaction works on the server, but a small window costs more than it saves.

Every turn restarted from the lane's last 64-token block boundary, because the chat template renders the previous reply differently from the tokens the server generated. Appends of 50 to 75 tokens took 230 to 375 ms.

Rejected:

- The prefill SDPA without FP32 accumulation: the 32K pass took 2.96 s instead of 3.41 s, but mean KL rose from 0.0359 to 0.0373.
- HiFi3 for the prefill score matmul, which ttnn recommends over HiFi4 with FP32 accumulation and which the decode score uses: mean KL 0.0383 instead of 0.0359, p99 0.362 instead of 0.423, top-1 0.945 instead of 0.941. The evidence is mixed, so prefill stays HiFi4.
- Mixed KV precision, not tried: a 64-token block takes 473 KB per chip (BFP8 K and V of 11 layers and the BF16 indexer keys). BFP4 values would make it 383 KB, which gains 23% more tokens but still does not fit 256K; only BFP4 keys and values (293 KB) would. BFP4 keys would change the QSA scores and attention, so 128K stays BFP8.
- Async scheduling as the default: no gain, and the first token comes one step later.

**Decision.** Kept all changes. `just serve-qwen4` keeps `--no-async-scheduling`, which MTP no longer requires. The 150 tok/s target is still not met. Decode stays near 100 tok/s because the target step of 4 rows takes 19.5 to 22 ms on the device. Prefill of a typical agent turn is bound by host dispatch below about 256 rows and by `select` at long contexts. The next steps are a traced prefill pass for small appends, a faster `select`, and a cheaper target step.

**Data.** [`2026-12-09-qwen4-agent-serving-round-2/`](2026-12-09-qwen4-agent-serving-round-2/): the sync and async replays, the final replays, and per-request numbers of the three live Pi runs (without their text).

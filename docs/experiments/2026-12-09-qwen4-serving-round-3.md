# Qwen4 serving, round 3: select, input pipelining and host verification

After [round 2](2026-12-09-qwen4-agent-serving-round-2.md), we sped up key selection and overlapped input writes with draft generation. Host verification let multi-token prediction (MTP) serve requests with logprobs, penalties, structured output or top-k above 64.

N300d, checkpoint e45bb9. Host timings were slower than in round 2. The recorded governor was `powersave`, which alone does not identify the CPU power profile. Device timings use synchronized wall time on a fake context of random tokens (`torch.manual_seed(0)`). The token hash covers every token of 2 x 56 MTP steps, 1 lane, 3 drafts.

We tested tt-models 3e331e (inputs written while a draft runs), 36bdce (`select`), 4885b3 (host verification).

## Where prefill spent time at 16K

Prefill is bound by the device, not the host. With all profiler markers kept (`tt-scope tracy --programs 7000`), a 1024-row pass at 16K is busy 981 ms of its 1054 ms span. The round-2 reading of a host-bound pass came from dropped markers. Caching the Python side of the pass (kernel paths, program descriptors) saved CPU time but no wall time, so it was reverted.

`select` was the largest single item of a long pass. A standalone call of 160 rows at 32K took 3.48 ms: 0.33 ms dispatch, 0.34 ms reading the scores and the rest in the scalar radix passes of one RISC-V per row. Two changes, with the same selected groups for every row:

| `select`, 160 rows at 32K                                    |    Time |
| ------------------------------------------------------------ | ------: |
| Before                                                       | 3.48 ms |
| Later radix passes read only the keys with the first digit   | 2.73 ms |
| Plus a second row per core on the other data-movement RISC-V | 1.89 ms |
| Every pass keeps only the keys with its digit (kept)         | 1.96 ms |

A 32K prompt in 2048-token passes now prefills in 29.5 s instead of 31.8 s; its last pass takes 2.25 s instead of 2.58 s. The decode token hash at 20K is unchanged (-2076905800095445166).

## Overlapping input writes with drafts

The decode step wrote about 10 small inputs per graph launch, 0.22 ms each time. Writes now go out while the previous graph runs (command-queue order keeps them after it), and unchanged positions and state are skipped. A step at 3K takes 27.3 ms instead of 27.8 to 28.1 ms with the same token hash. The target graph of 4 rows is still about 20 ms on the device, so this benchmark reaches about 135 tok/s at 3K, agent sessions about 100 to 115 tok/s, and the 150 tok/s target is not met.

## Which requests needed host verification

MTP now serves every request. The rows of a request that needs vLLM's sampler run in a step of their own. The target graph keeps a DRAM copy of its final mix (a hub-only copy kernel, because the grid is split), the head writes full logits for those rows, vLLM's sampler verifies the drafts, and `finish_speculative` commits the tokens and drafts the next ones by the drafter's argmax. Checks on a 4-lane server:

| Request | Result |
| --- | --- |
| greedy with `logprobs`, 110 tokens | same text as plain greedy, 107 tok/s |
| `presence_penalty`, top-k 200 | served |
| `json_schema`, `structured_outputs` choice | constrained (`{"zebra": 0}` for a haiku prompt) |
| `serve_check.py` arrival, cancel, prefix, seeded | pass |
| `serve_check.py` fallback | greedy diverges at tokens 14 to 29 |
| `serve_check.py` tools | all but streamed `required` |

The fallback divergence is the same with greedy neighbours and no host-verified request (28, 14, 48 and 29 tokens agree in both runs), so it comes from the rounding of different step widths, as in round 2. The streamed `tool_choice: "required"` request carries no grammar and returns the model's XML tool call as content; vLLM's non-streamed path parses the same text into a call. That gap is in vLLM's streaming front end, not in the backend.

## Replays against round 2

Replays (one-lane server, `just serve-qwen4 3 1`):

| Replay | Requests | Output tokens | TTFT total (round 2) | Decode tok/s (round 2) | Overall tok/s (round 2) |
| --- | --: | --: | --: | --: | --: |
| fix-bug | 24 | 3,801 | 16.2 s (16.4 s) | 104.7 (101.8) | 72.8 (71.0) |
| feature | 46 | 39,095 | 39.6 s (41.5 s) | 99.3 (96.7) | 90.3 (87.8) |
| explain | 7 | 855 | 7.5 s (7.6 s) | 115.8 (112.3) | 57.8 (56.5) |

Every replay produced the same output token counts as in round 2. The fix-bug replay on the 4-lane server gave 71.2 tok/s overall and 105.9 tok/s decode.

## Why 256K still did not fit

Memory toward 256K tokens: a 64-token block takes 473 KiB per chip (BFP8 K and V of 11 layers, BF16 indexer keys). One lane gets 944 MiB of KV, 133,952 tokens. 256K tokens need 4096 blocks:

| KV precision (K / V)  |   Block | 256K tokens |
| --------------------- | ------: | ----------: |
| BFP8 / BFP8 (default) | 473 KiB |    1892 MiB |
| BFP8 / BFP4           | 383 KiB |    1532 MiB |
| BFP4 / BFP4           | 293 KiB |    1172 MiB |

Only BFP4 keys and values come close, and they would still need 228 MiB more than the KV gets now, out of the 290 MiB spare margin and the 80 MB trace region. BFP4 values already cost about 30% more KL in the earlier precision study, and BFP4 keys change the QSA scores, so the default stays BFP8. `kv_dtype` already takes `bfp8/bfp4` for a mixed cache.

## Changes that saved no time

- Caching the Python side of a prefill pass: no wall-time gain, because the device is the bound.
- Candidate compaction after the first radix pass only: the same speed as after every pass on real scores (29.52 s vs 29.67 s for 32K), so the kernel keeps the simpler loop that compacts after every pass.

We kept all three changes. Masked SDPA, `mask` and the residual mixes now cost more than `select`. The [next profile](2026-12-09-qwen4-decode-bounds.md) measured expert reads and kernel latencies in the target graph.

[Replay results](2026-12-09-qwen4-serving-round-3/).

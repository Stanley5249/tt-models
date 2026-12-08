# Qwen4 agentic serving with native QSA and a 128K context

**Question.** Pi, a coding agent, ran at 30 to 60 tok/s against the Qwen4 server, well below the earlier benchmarks. What does a real single-user agent session cost, which parts of the server cause the gap, and can one request get a 128K context with QSA attention on the device?

**Setup.** tt-models d53fe5 (smaller KV cache, BFP8 KV), 3be826 (native QSA), e13a81 and 91dd54 (sampled MTP drafts), 4d254f and 2f993b (sparse prefill), 92a5ab, 95d82d and 46603c (QSA decode kernels), 5a6f01 and 1175f3 (128K on one lane), c66a76 (host snapshots), 371f05 (session replay); vllm-tenstorrent f69bb7; N300d. Pi ran three tasks on clones of small open-source projects, with its skills and context files off and every request forced to greedy by a capture proxy: fix a planted bug in itsdangerous, add a table format to tabulate, and explain bottle's routing. The sessions in `scripts/serve/sessions/` are those captures with local paths replaced.

    just serve-qwen4 3 1 Qwen/Qwen4-35B-A3B e45bb9529f2e6c3f4c2c91984926a3e1619f296d \
        "--additional-config='{\"tenstorrent\":{\"timing\":true}}'"
    pixi run python scripts/serve/replay.py scripts/serve/sessions/pi-feature.jsonl.gz

**Result.** The gap came from four places, each fixed on this branch:

- The MTP server rejected Pi's sampled requests until drafts could be sampled. Drafts now come from the drafter's top-64 distribution and are verified with min(1, p/q).
- Prefill compiled a new program for almost every pass shape, about 3 s per agent turn. Shapes now depend only on the pass rows and one of about 20 key widths, which the server compiles at startup.
- Sparse decode spent 26.4 ms in the target step at 3K tokens. A distributed select merge, a lighter K and V gather and a fused group score bring it to 21.9 ms.
- Decode graphs traced at the maximum length scored every key of a 128K context. The fused score reads only the groups up to the context: 22.2 ms at 3K, 23.7 ms at 32K and 28.1 ms at 120K, where dense attention takes 34.8 ms.

Accuracy: mean KL against the BF16 reference stayed 0.036 to 0.038 with native QSA (prefill 5000, and passes of 2001 and 5003). A needle in 19.5K and 110K tokens was found.

Live Pi sessions on the 128K one-lane server, all three tasks done correctly:

| Task    | Requests | Largest prompt | Output tokens | Mean TTFT | Decode tok/s | Overall tok/s |
| ------- | -------: | -------------: | ------------: | --------: | -----------: | ------------: |
| fix-bug |       24 |         16,960 |         7,587 |    0.86 s |           96 |            76 |
| feature |       46 |         33,389 |        13,564 |    0.91 s |          100 |            77 |
| explain |        7 |          8,679 |         1,799 |    1.45 s |          108 |            67 |

The step log of these runs shows why decode stays near 100 tok/s: a step keeps 2.96 to 3.08 of its 4 tokens and takes 29.4 ms below 8K tokens of context, 30.1 ms to 16K, 30.8 ms to 24K and 31.9 ms to 40K. The host adds about 0.3 ms per step.

Prefill of 2048 tokens takes 1.3 s at the start of a context, 3.2 s at 16K, 5.0 s at 32K, 8.7 s at 64K and 11.5 s at 94K, because each masked SDPA reads all the keys of the pass. A cold 110K-token prompt took 391 s.

The first replay sent the captured replies back, which differ from the server's own, so most turns missed the lane's state. The replay now sends the server's replies back as Pi would. Where a reply makes a different number of tool calls than the capture, the next request still misses. With only the lane's mark to restore, a miss computed the whole prompt again: 42 s at 33K tokens and 62 s at 41K. Snapshots of the four latest prompt ends now fall back to host memory, which takes 48 ms to save and 8.5 ms to restore 151 tensors; greedy decode after a device or host restore matched the reference for 64 of 64 tokens. In the feature replay, total TTFT fell from 157 s to 60 s and the longest from 62 s to 9.3 s.

| Replay (c66a76) | Requests | Output tokens |    Wall | TTFT total | Decode tok/s | Overall tok/s |
| --------------- | -------: | ------------: | ------: | ---------: | -----------: | ------------: |
| fix-bug         |       24 |         3,801 |  54.1 s |     16.5 s |        100.5 |          70.3 |
| feature         |       46 |        39,095 | 469.4 s |     60.4 s |         95.5 |          83.3 |
| explain         |        7 |           855 |  16.0 s |      8.3 s |        110.7 |          53.4 |

Greedy replies loop to the 8192-token limit in a few feature turns, which inflates its output tokens.

Rejected: four drafts. A step of 5 rows pads to 8 and took 38.5 ms, against 29.9 ms for 4 rows, so it would need 29% more tokens per step, while three drafts kept 3.57 of 4 at best. A 256K context: the KV cache alone would need about 1.9 GB per chip, which the weights leave no room for, even with BFP4 KV.

**Decision.** Kept. `just serve-qwen4 3 1` serves one request with a 128K context. The 150 tok/s target for one agent is not met: decode runs at about 100 tok/s and time to first token takes 15% to 50% of an agent's wall time. A step must fall from about 30 ms to 20 ms at three tokens per step, which needs a faster target step rather than more drafts. Long-context prefill would gain most from attending each chunk to the union of its rows' selections instead of all keys.

**Data.** [`2026-12-09-qwen4-agentic-serving/`](2026-12-09-qwen4-agentic-serving/): replay results per request, and the feature replay before host snapshots.

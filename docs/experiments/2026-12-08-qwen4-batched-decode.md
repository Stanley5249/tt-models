# Qwen4 batched decode across requests

The default server used four lanes and three drafts. All four matched their solo runs. With eight lanes and no drafts, two prompts diverged at near-ties.

tt-models da7f2e (lanes), 4443b4 (router top-k), 90c962 (lane compaction), 25f3a6 (short prompt tails in steps) and 177e90 (block-boundary marks); vllm-tenstorrent 887298; N300d. A step runs L lanes of T rows each, one request per lane (`Qwen4TT.run`). Each lane has its own GDN and PLE state, and the KV cache is vLLM's paged blocks. The GDN kernel runs the lanes on the same cores, two lanes per core group. The other programs see one tile of L·T rows.

## Reproducing the benchmarks

Run the [lane comparison script](https://github.com/Stanley5249/tt-models/blob/33219b4eb4cb3b8ce1f3efbe4ee23bf3c082e34c/scripts/accuracy/qwen4_lanes.py) at tt-models `33219b4`. Set `c` to the concurrency under test.

    pixi run python scripts/accuracy/qwen4_lanes.py --lanes 4 --depth 3
    just serve-qwen4   # 3 drafts, 4 lanes
    pixi run vllm bench serve --backend openai-chat --base-url http://127.0.0.1:8000 \
        --endpoint /v1/chat/completions --model qwen4 --tokenizer "$snapshot" \
        --trust-remote-code --dataset-name random --random-input-len 128 \
        --random-output-len 128 --num-prompts $((4 * c)) --max-concurrency $c \
        --ignore-eos --temperature 0
    pixi run python ../vllm-tenstorrent/scripts/bench_agentic.py --label qwen4 \
        --model qwen4 --tokenizer Qwen/Qwen4-35B-A3B --trust-remote-code --clients $c

## When batched and solo tokens agree

With four lanes and three drafts, all four lanes produced the same 48 greedy tokens batched as alone (`qwen4_lanes.py`). Configurations with different tile heights round differently: with 8 lanes and no drafts, two of eight prompts split from their solo runs at near-ties (tokens 4 and 26). Mean KL against the reference stayed 0.0281 at width 1 and 0.0282 at width 4 on one short text with BF16 KV. The record does not identify the text. The [four-text check](2026-12-08-qwen4-consolidation.md) scored 337 positions and gave 0.0676 at width 4.

Greedy MTP decode of real prompts, 48 tokens per lane, all lanes busy:

| Lanes × rows  | ms/step | Aggregate tok/s |
| ------------- | ------: | --------------: |
| 1 × 4 (alone) |      23 |         112-129 |
| 4 × 2         |      32 |             223 |
| 4 × 4         |      48 |             211 |
| 8 × 1         |      38 |             217 |
| 8 × 2         |      51 |             252 |

Experts set the ceiling. At 4 × 4 with distinct tokens, one GDN layer takes 460 µs in the routed experts, 160 µs in the two hyper-connection mixes, 160 µs in GDN, 75 µs in the router, 70 µs in out_proj and 57 µs in in_proj. Sixteen independent tokens route to about 100 of 256 experts. At 0.88 MB of BFP4 weights per expert and chip, the experts read about 196 GB/s per chip, close to the DRAM limit. Timing with the same token in every row hides this: it measured 32.7 ms for the 4 × 4 target instead of about 45. Each lane also holds 56 MB of state per chip, so DRAM caps the lanes before the experts do. An aggregate of 1,000 tok/s would need about 32 lanes.

## Three changes to scheduling and prefix reuse

Serving changes, each measured on the server:

- **Compaction.** A step costs as much as its highest lane. A lone request left in lane 3 ran at 36 ms per step. The adapter now moves the highest lane into a free lower one (`Qwen4TT.move`, 7.3 ms, bit-exact), so it runs at 23 ms.
- **Prompt tails.** A prefill pass costs about 190 ms up to 128 rows, because it gathers every layer's weights. Steps of 8 rows take 127 ms for 40 tokens. Tails up to 40 tokens now run in steps, which every lane shares. Four chat prompts of about 35 tokens arriving together went from 765 to 508 ms TTFT.
- **Marks.** vLLM's prefix cache holds whole blocks, so the next turn of a conversation starts at the last block boundary, before the end of the lane's sequence. Each lane now copies its state after the step that crosses a boundary. That step's rows are not folded in yet, so dropping some of them gives the state at the boundary. Restored into another lane, a mark taken at position 64 continued the reference for 14 tokens and then split at a near-tie, as different step widths do; a reset lane missed the first token. This costs two of the four general snapshots, which leaves 320 MiB of KV per chip.

## Random requests and multi-turn conversations

Random 128-token prompts and answers (worst case for drafts), at 25f3a6. [Results](2026-12-08-qwen4-batched-decode/)

| Concurrency | Mean TTFT | Mean TPOT | Output tok/s |
| ----------: | --------: | --------: | -----------: |
|           1 |    293 ms |   10.3 ms |           80 |
|           2 |    441 ms |   14.2 ms |          112 |
|           4 |    610 ms |   26.1 ms |          127 |

Agentic benchmark, 4 conversations of 8 turns, 4K-token system prompt, about 8K tokens of context per request:

| Clients | Revision | Mean TTFT | Later turns | Mean TPOT |    Wall |
| ------: | -------- | --------: | ----------: | --------: | ------: |
|       1 | 25f3a6   |    1.16 s |      1.05 s |    8.7 ms |  73.6 s |
|       1 | 177e90   |    1.14 s |      0.86 s |    8.6 ms |  72.3 s |
|       4 | 25f3a6   |    3.82 s |      3.79 s |     84 ms | 122.6 s |
|       4 | 177e90   |    3.14 s |      1.60 s |     46 ms |  76.0 s |

With four clients, the first turns arrive together and recompute their prompts after the shared 4K-token snapshot, so they dominate the mean TTFT. Prefill passes of one lane still stall the others: the 99th-percentile gap between tokens is 1.6 s.

## Rejected changes and remaining limits

Rejected: traced prefill passes. A 128-row pass traced per lane cut host time from 175 to 3 ms, but the device still took 170 ms, so TTFT did not change. ttnn's chunked delta rule also uploads constant tiles on every call unless the caller passes them in. Lanes of 16 rows for short prompts need the GDN kernel to stack more than two token blocks per face.

The router's top-k scan now reads 16 logits of a face row at a time in expert order. It went from 42 to 36 µs at one row and from 78 to 63 µs at 16 rows, with the same routes. Gemma's device tests pass.

The single-user decode (about 115 tok/s) and aggregate (about 250 tok/s at best) targets of 200 and 1,000 tok/s are out of reach while the routed experts read their weights at the DRAM limit and each lane holds 56 MB of state per chip. Next candidates are batched prefill passes across lanes, which would end the stalls, and fewer drafts when every lane is busy (4 × 2 beats 4 × 4 on both latency and throughput).

[2026-12-08-qwen4-batched-decode/](2026-12-08-qwen4-batched-decode/): benchmark JSON.

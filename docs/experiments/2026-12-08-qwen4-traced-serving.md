# Qwen4 single-request traced serving on N300d

The [target-only server](https://github.com/Stanley5249/tt-models/blob/232183eb78ad94bdd8c92d5c758b87e6dd8df824/docs/qwen4.md#single-request-traced-serving) handled one request within the dense attention window. It returned the full vocabulary to the backend sampler. Longer contexts and concurrent requests still used the hybrid model. See [the device decoder decision](2026-12-08-qwen4-consolidation.md) for what replaced it.

## Single-request throughput

Checkpoint e45bb9, four OpenMP and MKL threads, Rust vLLM frontend, N300d, local HTTP connection. Each run used two seeded random chat requests at concurrency one with 128 requested input and 128 output tokens, temperature zero and EOS ignored. The chat template brought total input to 300 tokens. Every run returned 256 output tokens. Decode rate is 1000 divided by mean TPOT in milliseconds. TTFT includes prompt processing. The short runs give little precision for small differences.

| tt-models variant | Backend revision | Mean TTFT | Mean TPOT | Decode tok/s |
| --- | --- | --: | --: | --: |
| Original hybrid MTP, 015e1c | e8672b | 3.60 s | 135.74 ms | 7.37 |
| Traced one-draft prototype¹ | e8672b | 0.54 s | 10.12 ms | 98.84 |
| Traced three-draft prototype, 3bdcf3 | 369258 | 0.52 s | 9.34 ms | 107.02 |
| Hybrid MTP after sharing the head, c0b087 | e8672b | 2.98 s | 132.38 ms | 7.55 |
| Traced target, c0b087 | e8672b | 0.46 s | 14.91 ms | 67.07 |
| Traced target with fused attention gate, c53bfc | e8672b | 0.47 s | 15.08 ms | 66.30 |

¹The one-draft run used the working tree between 015e1c and 3bdcf3, before configurable verification depth. The hybrid server had 32K context capacity, four slots and prefix caching enabled. Traced runs had 2K capacity, one slot and prefix caching disabled. All runs used the same C1 workload. The retained path also returned logprobs, constrained a sampled completion to a two-choice grammar and completed a 280-token prompt across scheduler chunks.

Run the following against the server on port 8123, with `snapshot` set as in the guide. [Individual benchmark results](2026-12-08-qwen4-traced-serving/)

```sh
pixi run vllm bench serve --backend openai-chat --base-url http://127.0.0.1:8123 \
    --endpoint /v1/chat/completions --model qwen4 --tokenizer "$snapshot" \
    --trust-remote-code --dataset-name random --random-input-len 128 \
    --random-output-len 128 --num-prompts 2 --max-concurrency 1 \
    --ignore-eos --temperature 0
```

## Why multi-token verification stays experimental

Three distinct prompts each generated 128 greedy tokens. The target-only server matched the standalone target at every position. Repeating the prose prompt after another request returned identical IDs. These comparisons use the same quantized target. They measure serving parity, not checkpoint accuracy. Earlier [BF16 comparisons](2026-12-08-qwen4-residual-injection.md) cover the hybrid decoder.

| Prompt                    | First difference with one draft | First difference with three drafts |
| ------------------------- | ------------------------------: | ---------------------------------: |
| Python primality function |                             100 |                    All 128 matched |
| Printing press history    |                              30 |                                 30 |
| Capital of France         |                              33 |                                 48 |

Positions are zero-based against target-only serving. One draft averaged 1.72 emitted tokens per verification on the random benchmark and three averaged 2.50. Both trials returned plausible text. Token IDs expose the disagreement. [Prompts and IDs](2026-12-08-qwen4-traced-serving/parity.json)

## Where verification first diverged

At absolute input position 120 in the Python case, a probe reset the target and replayed the identical prefix before each width. The single-row eager head ranked token 198 above 513 by 0.055 logits. Two rows ranked 198 first by 1.741. Four rows ranked 513 first by 0.053. Replacing all three future tokens at width four changed no first-row logits. With widths one and two, the first block's relative residual difference was 0.0014. At layer 21 the relative difference in MoE output reached 0.308. Width-dependent activations can change the winner well before the sampler. Run the [width probe](2026-12-08-qwen4-traced-serving/probe_width.py) at 3bdcf3 with the recorded IDs and the decoder weight cache. [Layer and logit measurements](2026-12-08-qwen4-traced-serving/width-probe.txt)

A second probe at c53bfc inspected six boundaries within layer zero on that same prefix. Two one-row runs were bit-identical at all six. The first hyper-connection mix already differed in 12 BF16 elements across the two chip readbacks at width two, before the GDN input projection. By the GDN output projection the relative L2 difference was 0.00141, and by the MoE output it was 0.00277. Rewriting the recurrent operator alone would leave an earlier width dependence to resolve. [First-layer measurements](2026-12-08-qwen4-traced-serving/first-layer-width.json)

A separate trial at cc8b82 padded every decode verification to four rows and masked inactive positions. It compared no draft, one draft and three drafts using that same physical shape. Three drafts matched the fixed-width single-token control for the Python prompt but diverged on prose at position 3 and on the capital question at 90. Fixing the shape still allows differences when groups of recurrent updates commit. The speculative branches remain available for debugging. [Fixed-width results](2026-12-08-qwen4-traced-serving/fixed-width.json)

## Simplification

The prefill loop and LM-head packing now serve both entry points. Attention concatenation applies the output gate before writing the heads, eliminating the separate gate program, reader, writer and intermediate tensor. On seeded BF16 inputs with eight heads per chip and head dimension 256, all output elements matched the earlier kernels at 1, 2, 4, 8 and 32 rows. Four groups of 100 trace replays per variant gave medians of 20.78 and 17.14 µs at one row, and 20.70 and 18.15 µs at four. Eight rows took 20.87 and 21.47 µs. The end-to-end timing above does not establish a serving speedup from fusion. [Kernel measurements](2026-12-08-qwen4-traced-serving/attention-gate.json)

The starting snapshot 015e1c includes the incoming uncommitted work. Count physical net lines added since pre-Qwen tt-models 58e4c4 and vllm-tenstorrent 20cff9 using `git diff --numstat` on `src`, `scripts` and `pyproject.toml` in both repos. This includes shared operator changes, serving integration and benchmark drivers. It excludes tests, records, lockfiles and generated artifacts. The count moved from **7,416 to 7,388** at c53bfc and backend e8672b. The 50% target is 3,708. Counting runtime source alone gives 7,178 to 7,150. The observed verification mismatch prevents using the faster prototype as a replacement for the target path, and longer contexts still require the sparse indexer in the hybrid implementation.

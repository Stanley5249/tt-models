# Ordered verification and single-request Qwen4 serving on N300d

The recovered three-draft decoder served the original Python primality prompt at 150.0 tokens/s. Changing the GDN update to use the same order across verification widths resolved the observed token mismatches against its own target. The change also increased four-row verification latency. We archived the ordered implementation as `archive/qwen4-ordered-gdn`. The [consolidated decoder](2026-12-08-qwen4-consolidation.md) kept the previous update order.

## Single-request streaming

One N300d, checkpoint e45bb9, one slot, context capacity 2048, no prefix cache, greedy sampling, EOS ignored and 128 output tokens. The client posted the same chat-formatted text to the local vLLM completions endpoint for each request. Each first event contained one token. The rate divides the 127 remaining tokens by client time from first to last token event. The table gives the median of three requests following one warmup. The historical standalone 152.4 measurement used this Python prompt. The [previous report](2026-12-08-qwen4-traced-serving.md) used seeded random requests for the serving comparison.

| tt-models revision | Decode strategy | Warm median tok/s | Stream events including first |
| --- | --- | --: | --: |
| 3bdcf3 | Three chained drafts | 150.0 | 38 |
| b5dee3 | Seven chained drafts | 138.2 | 28 |
| 4c5b15 | Three chained drafts plus up to four tokens from a matching sequence suffix | 142.7 | 38 |
| 7d110e | Ordered GDN, three chained drafts | 128.6 | 40 |
| 7d110e | Ordered target, one token at a time | 64.5 | 128 |
| b796c4 | Ordered GDN, coalesced state transfers, three drafts | 128.0 | 40 |

All speculative servers used the existing vllm-tenstorrent revision 369258. At the revision in each row, use the prior traced server configuration, set the speculative depth to 3 or 7 as above and run the [stream client](2026-12-08-qwen4-ordered-verification/stream.py). The target control omits the speculative configuration. All three recovered-decoder trials matched the saved serial IDs on the Python prompt. On prose and the capital question the suffix trial first diverged at tokens 49 and 48. [Stream timings](2026-12-08-qwen4-ordered-verification/streamed.json) · [Completion IDs](2026-12-08-qwen4-ordered-verification/ids.json)

## Reproduce the three-draft run

For the three-draft server, set `snapshot` to the checkpoint directory and run these commands at tt-models `3bdcf3` with vllm-tenstorrent `369258`.

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 VLLM_USE_RUST_FRONTEND=1 \
  pixi run --locked vllm serve "$snapshot" --port 8123 --host 127.0.0.1 \
    --served-model-name qwen4 --language-model-only --trust-remote-code \
    --max-model-len 2048 --max-num-seqs 1 --max-num-batched-tokens 256 \
    --no-enable-prefix-caching --no-async-scheduling \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --additional-config '{"tenstorrent":{"model":"tt_models.models.qwen4.traced:TracedQwen4"}}'
```

## Width, recurrent updates and rollback

At the previously failing absolute position 120, revision 98b80d assigns each token its own reduction tile and fixes each HyperMix worker's position within that tile. Six boundaries in layer zero were then bit-identical for the first row at widths one, two and four. With four known tokens after the same prefix, the first row matched a singleton run through all 40 layers. On rows two through four and the following singleton, GDN emitted the first differing values. Both chips agreed exactly with their singleton inputs through the GDN input projection. Feeding that same GDN one row at a time while batching the rest of the decoder restored exact layer outputs on all five positions in the observed chip readback. [Ordered GDN diagnostic](2026-12-08-qwen4-ordered-verification/ordered_probe.py) · [Boundary and replay measurements](2026-12-08-qwen4-ordered-verification/boundaries.txt)

Revision 7d110e recovers the earlier direct recurrence, stores a state after each token and selects the accepted prefix's state and convolution history on the following step. Standalone one- and three-draft generation matched the new serial decoder on all 384 tokens across three prompts. Actual three-draft vLLM and actual target-only vLLM gave identical IDs on the same prompts and a repeated request. The new serial and recovered serial decoders first differed at positions 44, 3 and 31. At b796c4, gathering each head's state in a single bank preserved all four served completions. [Standalone results](2026-12-08-qwen4-ordered-verification/standalone.json) · [Completion IDs](2026-12-08-qwen4-ordered-verification/ids.json)

Against the saved official BF16 reference, 40 singleton teacher-forced positions covered English, Python and Japanese over all 248,320 logits. The recovered decoder agreed on the top token at 34 positions and the ordered banked decoder agreed at 35. Mean KL increased from 0.0875 to 0.0929 nats, driven by the Japanese sequence. These short checks leave broader checkpoint accuracy unresolved. [Per-sequence quality results](2026-12-08-qwen4-ordered-verification/accuracy.json)

## Time and code budget

On the previous two-request random C1 workload, b796c4 returned 256 tokens at 99.99 tokens/s with mean TTFT 615 ms. Synthetic device trace measurements averaged 20 replays after warmup. Target widths 1, 2, 4 and 8 took 14.63, 16.77, 21.19 and 29.70 ms. With this measured four-row latency, even four accepted tokens and zero drafting or scheduler time give 188.8 tokens/s. Eight rows provide more headroom, but seven sequential draft passes reduced actual throughput in the recovered decoder. Coalescing state transfers produced no clear end-to-end improvement. [Random serving benchmark](2026-12-08-qwen4-ordered-verification/random-serving.json) · [Trace timings](2026-12-08-qwen4-ordered-verification/boundaries.txt)

Using the [original cross-repository counting method](2026-12-08-qwen4-traced-serving.md#simplification), the retained implementation is 7,388 lines. Ordered verification and serving at 7d110e total 7,135 lines, including 155 in the backend. Banked state at b796c4 totals 7,140. The original baseline was 7,416 and the requested limit is 3,708. The traced implementation still supports only one sequence and dense attention up to its context limit. The existing sparse long-context and multiple-sequence paths remain necessary. On b796c4, static checks, all 14 host tests and all 14 device tests passed.

# How profiling helped speed up Gemma 4 inference

With 16 concurrent requests, the server could initially run only four at a time. When the server began [processing all 16 together][shared], the first token arrived sooner on average, but the wait between later tokens grew. Server throughput nearly doubled. These [three measurements](https://github.com/Stanley5249/tt-skills/blob/main/skills/tenstorrent/references/glossary.md#serve-many-requests) capture different parts of the same workload.

The experiments used tt-scope to profile Gemma 4 on a single N300d card with two Wormhole chips. The tests used Google's Gemma 4 26B-A4B quantization-aware checkpoint. The model used two [block floating-point formats](https://github.com/Stanley5249/tt-skills/blob/main/skills/tenstorrent/references/glossary.md#tensors-in-memory), BFP4 for expert weights and BFP8 for other weights. The [revision covered here][head] ran with TTNN 0.82.0, vLLM 0.32.0 and tt-scope 0.5.0. Earlier tests used a different stack.

Read each comparison on its own. Runtime versions and generation settings changed between experiments, so the [results][summary] do not give a single overall speedup. The [glossary](https://github.com/Stanley5249/tt-skills/blob/main/skills/tenstorrent/references/glossary.md) explains the metrics. The [appendix](gemma4-optimization-with-tt-scope-appendix.md) covers timers, code revisions and validation limits.

## Send back only the scores the host needs

For [one request][r1], replaying the recorded device commands took 39.3 ms. Reading the next-token scores (logits) back to the host took another 9.1 ms. The model sent a full tile of 32 rows even though only one row held results. The rest was padding.

The [new readback path][rowdiff] used `ttnn.to_layout` to put the logits in row-major order on the device. Then `ttnn.to_torch` could read just the useful rows. At batch size one, [readback fell from 9.1 to 0.6 ms][r1]. That measures the transfer back to the host, only part of a decode step.

## Read expert weights in larger blocks

Gemma 4 has 128 expert networks. A router chooses eight for each token. At batch sizes two through four, `ttnn.sparse_matmul` read the selected weights one tile at a time. A [Tracy capture at batch size four][batched] put the read rate at about 85 GB/s.

The [custom kernels][expertcode] divided the reads among DRAM banks and fetched larger blocks. They also applied the GELU activation, weighted each expert's result and summed all eight results. The first version handled one request. A later version handled two through four.

At batch size four, the kernels reached about 204 to 226 GB/s. The time inside [`model.decode`][batched] fell from **56.49 to 35.42 ms**. The dense feed-forward network (MLP) also switched to these kernels in the same comparison.

## Pack each request into three tiles

Each request had 2,816 values in its hidden state. The old layout spread them across 88 tiles. With four requests, only four of the 32 rows in each tile held data. On chip 0, normalization, addition, layout changes, slicing and concatenation between matrix multiplications took [about 7 ms][boundaries].

The [new layout][boundarycode] packed each request into three FP32 tiles. The two chips exchanged partial sums using a three-tile all-gather. Each chip then combined the sums, normalized the values with RMSNorm, added the residual and applied the layer scale in one operation.

At batch size four, `model.decode` fell from **34.95 to 29.49 ms**. With four concurrent requests, time per output token (TPOT) fell from 36.17 to 30.77 ms. The [comparison][boundaries] also included a new router and a switch from BF16 to FP32 for the residual.

## Share expert reads across requests

Two requests can choose the same expert. The old code fetched its weights twice. In a [test with synthetic hidden states][expertcheck], 16 requests made 128 selections but used only 84 to 86 distinct experts. The [old scratch space][shared] also limited decode to four requests.

The [router and expert kernels][expertcode] built a list of distinct experts for the step. One read served every request that chose that expert. The change also enlarged the scratch space and redistributed the work across cores.

At batch size four, [time inside `model.decode` fell from 28.81 to 26.01 ms][shared]. The serving test used 16 concurrent requests, each with 128 input and 128 output tokens. The baseline ran four requests at a time while the rest queued.

TPOT measures the average wait between tokens after the first.

| With 16 requests | [Up to 4 at once][round3] | [Up to 16 with shared reads][shared] |
| --- | --: | --: |
| Mean time to first token (TTFT) | 12.2 s | 2.92 s |
| Time per output token (TPOT) | 30.08 ms | 51.54 ms |
| Total output tokens/s | 115.7 | 216.2 |

## Process short prompts together

When vLLM scheduled several prompts at once, the adapter ran prefill separately for each request. Each pass read the weights again. The [estimated fixed cost for a short prompt][round3] was about 110 ms.

The [adapter][prefillcode] grouped short prompt chunks from the same scheduler step. Projections, the MLP and the experts ran across the group. Attention still used each request's own keys and values.

For 15 prompts of 144 tokens each, [standalone prefill fell from 3.30 to 1.45 seconds][round3]. With 16 concurrent requests, TTFT fell from 2.92 to 1.39 seconds. The serving comparison also included a parallel router change.

## Other changes by bottleneck

### Routing and expert computation

**Choose experts and combine their outputs.** Routing took 218 µs per layer. `topk_router_gpt` combined top-k selection and softmax over the selected scores. The model applied each routing weight before the expert's down projection and used `fast_reduce_nc` instead of `ttnn.sum` for the eight outputs. [Routing fell to 80 µs per layer][r1].

**Use more cores.** Padding the gate and up projections from 352 to 384 values per chip let `sparse_matmul` use 24 cores instead of eight. [Time per layer fell from 172 to 118 µs][r1].

**Group prompt tokens by expert.** Groups of 32 consecutive tokens typically selected nearly all 128 experts. For a 2,048-token prompt, each group read about 180 MB of expert weights per layer. The host read each token's top eight choices and grouped tokens by expert. Each chunk then read one expert's weights once. [Standalone prefill fell from 5.36 to 1.49 seconds][r1].

**Split the router work.** At batch size one, `topk_router_gpt` spent most of its 71 µs per layer selecting the top scores. [Eleven cores][r2] computed partial scores. A RISC-V core combined them, selected eight experts and applied softmax. Extending the router to [batches of two to four][multirouter] reduced `model.decode` at batch size four from 34.8 to 33.8 ms. At batch size 16, the router took 145 µs. Sharing selection across cores kept the output unchanged and [reduced decode from 49.80 to 47.56 ms][round3].

### Attention and data layout

**Process queries, keys and values together.** Decode used to normalize Q, K and V separately and apply rotary position embeddings (RoPE) to Q and K. A single RMSNorm and RoPE pass handled all three by setting cosine to one and sine to zero for V, leaving V unchanged by the rotation. After splitting the heads, the code wrote K and V directly to the cache. [Operations per layer fell from 17 to eight][r1].

**Combine normalization and rotation.** Tracy showed 68 to 120 µs per layer for Q/K normalization and RoPE. Waking the PyTorch thread pool after a device wait also cost 1 to 2 ms per step. Combining the device operations and building host inputs on one thread together [reduced `model.decode` at batch size 16 from 56.05 to 49.81 ms][round3].

**Read longer blocks of keys.** Scaled dot-product attention read 64 positions at a time. It could read 128 when the page table length times the KV block size was divisible by 128. Otherwise it kept the 64-position path. At batch size one with 2,048 positions, [`model.decode` fell from 18.33 to 18.03 ms][round3].

**Write the packed layout directly.** At batch size 16, packing the attention output into three tiles took 36 µs. Reusing the MLP down-projection kernels let the output projection write those tiles directly. [`model.decode` fell from 47.48 to 46.49 ms][round3].

### Memory and communication

**Sum on each chip.** A padded row of 2,816 values took 43 µs with `ttnn.all_reduce`. The replacement gathered both partial sums with `all_gather_async` and added them locally with `fast_reduce_nc`. [Replay time for one request fell from 30.9 to 30.1 ms][r2].

**Reuse the expert kernels for the dense MLP.** The original matrix multiplications took about 83 µs per layer, plus 16 µs between them. Reading by DRAM bank [reduced replay time for one request from 19.7 to 18.65 ms][r2].

**Choose reader cores separately for each chip.** The original DRAM-sharded matrix multiplication and expert kernels used chip 0's layout for both chips. Different cores were disabled on each chip. Chip 1 took [0.55 ms longer per step][round3] to compute the output scores in the language model head. Both chips waited at the all-gather. With [chip-specific readers for the head][round3], the time inside `model.decode` for one request fell from 16.95 to 15.84 ms.

**Reuse identical RoPE inputs.** Each request sent 21 FP32 tiles from the host. [Removing duplicates][reassessment] left 11. At batch size 16, time through full logits readback, before choosing the token, [fell from 37.68 to 37.18 ms][audit].

**Use fewer workers for small transfers.** [Three- and six-tile all-gathers][reassessment] used one fabric worker per link instead of two. Larger transfers kept two. At batch size one, time through full logits readback, before token selection, [fell from 15.39 to 15.21 ms][audit].

### Scheduling and token selection

**Skip inactive requests.** vLLM padded the batch to `max_num_seqs`. With a limit of four, one active request still ran as four. The model skipped rows with position -1 and captured a Metal Trace for each active batch size. For one active request, [trace execution fell from 62 to 32 ms][r1].

**Sort fewer scores.** With the checkpoint's top-k of 64 and top-p of 0.95, vLLM's CPU sampler spent about 19 ms per step sorting the vocabulary on one PyTorch thread. The adapter selected the top candidates first, then applied vLLM's temperature, top-k and top-p rules. At concurrency one, [TPOT fell from 52.8 to 36.4 ms][r1].

**Apply the soft cap after selection.** The host spent 0.34 ms per request limiting the magnitude of 262,144 logits. The transformation preserves rank, so greedy and top-k paths could select candidates first and transform only their scores. At concurrency four, [TPOT fell from 37.75 to 36.44 ms][softcap].

**Return only local winners for greedy decoding.** At batch size 16, [reading all logits took 3.683 ms][reassessment]. Each worker instead returned the highest score and token ID in its part of the vocabulary for each request. The host picked the overall winner. Including token selection, [decode fell from 41.24 to 36.01 ms][audit] with identical token choices. Every active request had to use greedy decoding without asking for log probabilities. The checkpoint's default sampling path saw no gain.

[head]: https://github.com/Stanley5249/tt-models/commit/342e751a47665fda8e52bf407cb13f7f544d10a1
[summary]: ../experiments/2026-11-23-results-summary.md
[reassessment]: ../experiments/2026-11-25-gemma4-decode-readback.md
[rowdiff]: https://github.com/Stanley5249/tt-models/commit/af22fec026acd72a26439f0d46bd2cf118da8473
[r1]: ../experiments/2026-11-17-decode-round-1/report.md
[r2]: ../experiments/2026-11-19-decode-round-2/report.md
[expertcode]: https://github.com/Stanley5249/tt-models/blob/342e751a47665fda8e52bf407cb13f7f544d10a1/src/tt_models/models/gemma4/expert_stream.py
[batched]: ../experiments/2026-11-21-batched-expert-streams.md
[boundarycode]: https://github.com/Stanley5249/tt-models/blob/342e751a47665fda8e52bf407cb13f7f544d10a1/src/tt_models/models/gemma4/boundary.py
[boundaries]: ../experiments/2026-11-21-compact-boundaries-multi-row.md
[round3]: ../experiments/2026-11-23-decode-serving-round-3.md
[prefillcode]: https://github.com/Stanley5249/tt-models/blob/342e751a47665fda8e52bf407cb13f7f544d10a1/src/tt_models/models/gemma4/vllm_adapter.py#L332
[shared]: ../experiments/2026-11-23-shared-expert-reads.md
[audit]: ../experiments/2026-11-25-decode-readback-audit.md
[multirouter]: ../experiments/2026-11-21-router-op-multi-row.md
[softcap]: ../experiments/2026-11-21-lazy-softcap.md
[expertcheck]: https://github.com/Stanley5249/tt-models/blob/342e751a47665fda8e52bf407cb13f7f544d10a1/scripts/kernels/expert_stream_check.py#L82-L106

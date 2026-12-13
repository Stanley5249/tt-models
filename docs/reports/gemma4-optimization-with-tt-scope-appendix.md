# Gemma 4 measurements and limits

[Back to the report](gemma4-optimization-with-tt-scope.md)

## Decode timers

The [glossary](../glossary.md) explains what a decode step does. The benchmarks below stop at different points in that step.

- **Time inside `model.decode`.** The [November benchmark][oldtimer] called the model directly, outside vLLM. The call prepared inputs, copied them to the device, ran the model and returned logits to the host with the default soft cap. The timer excluded prompt prefill, the first warmup step and the final choice of token by `argmax`.
- **Time through token selection.** The [2026-11-25 audit][audit] included the choice of the winning token when it compared greedy decoding paths. Its separate input and communication tests stopped at full logits readback.
- **Replay time.** The [single-request experiments][r2] timed a blocking call to `execute_trace` on the host without the profiler. A capture's sum of kernel durations on one chip measures different work and can count overlapping intervals more than once.

The [2026-11-29 integration](../experiments/2026-11-29-gemma4-integration.md) changed the benchmark. In the [current script](../../scripts/bench/decode.py), both modes execute a traced step and read tokens back. The `fed` timer also includes sending tokens, positions and page tables to the device. In `chained` mode the device supplies its own next input. The `logits` option adds full logits readback. Prefill and warmup are outside the reported sample. The default is five warmup steps.

## How tt-scope informed the changes

The 2026-11-19 analysis grouped operations by chip and layer across nine Tracy captures from tt-scope v0.4.0. Each capture covered three decode steps at batch size one. Adding the report's `OP TO OP LATENCY` column gave about 395 ms for a step that lasted about 34 ms. The first operation included time before the replay. Using firmware start and end cycles gave about 0.8 ms of gaps within the replay, so the agent investigated kernel time next. [Analysis][findings] and [script][breakdown]

The agent used unprofiled timings or serving tests to decide which changes to keep. The [original capture at batch size four][rawbatch] used this command:

```sh
pixi run tt-scope tracy scripts/profile_workload.py --programs 8000 -- --batch 4 --decode-steps 2 --trace
```

The script [now lives under `scripts/profile/`][workload]. The `--programs` option sizes the profiler buffer. On [2026-11-22][stack], some cores lost markers at both 8,000 and 12,000 programs, so the capture at batch size four used 20,000.

At the time, tt-scope's operations report lacked some of the groupings needed for the analysis. When the operation count per layer changed, the [analysis script][breakdown] needed a new grouping. Several custom operations appeared as `ttnn.generic_op`, so we used tensor shapes and core counts to [tell them apart][round3]. The [2026-11-25 investigation][reassessment] also captured memory and NoC traffic. The records do not tie a specific speedup to either capture.

## Measurement conditions

On 2026-11-22, TTNN changed from 0.81.1 to 0.82.0 and tt-scope from 0.4.0 to 0.5.0. Both runs used vLLM 0.32.0. With the [same model code][0d46091], TPOT at concurrency one fell from 18.10–18.16 to 17.46–17.47 ms. The [runtime change][stack] alone accounts for that comparison.

### Reading fewer weights and moving less data

**Logits readback.** The [2026-11-17 test][r1] timed the transfer separately from trace execution.

**Expert reads by DRAM bank.** On 2026-11-19 the [single-request kernels][775e4ec] cut [replay time from 30.1 to 24.1 ms][r2]. The [2026-11-21 extension][0e65f24] handled batches of two to four. In the [original capture at batch size four][rawbatch], `ttnn.sparse_matmul` took 20.5 ms of kernel time on chip 0. The 85 GB/s estimate assumed 32 expert slots.

The new gate and up readers fetched 6 KB at a time. In the [second capture][rawbatchafter], total kernel time on chip 0 fell from 50.86 to 31.45 ms. Reads reached about 204 GB/s for gate and up and 226 GB/s for the down projection. The [unprofiled decode comparison][batched] included the dense MLP switch.

**Three-tile layout.** The [2026-11-19 version][dab3331] handled one request and the [2026-11-21 version][333c5e8] handled two to four. At batch size four, the [original capture][rawboundary] showed 60 all-gathers taking about 3.3 ms. Against the [new capture][rawboundaryafter], chip 0 went from 1,778 operations to 784 and from 30.55 to 24.83 ms of total kernel time.

At concurrency four, throughput rose from 96.9 to 111.3 tokens/s. The [unprofiled decode and serving comparisons][boundaries] included the [multi-request router][7a3ccaf] and the change from BF16 to FP32 residuals. They cannot isolate the gain from packing and combining operations.

**Shared expert reads.** The [2026-11-23 kernel test][expertcheck] used `torch.randn` to generate hidden states, then applied RMSNorm and real model weights. At batch size four, 32 selections reached 29 to 30 distinct experts. These counts describe synthetic inputs, not a prompt workload.

The [same change][0499452] raised `STREAM_ROWS` from 4 to 16 and split router work by expert tile. Above ten requests, fewer cores handled each request's final operations. At batch sizes 9 to 15, attention joined heads with `permute`. Sharing reads alone cannot explain the [latency change at batch size four][shared].

**Batched prefill.** On 2026-11-23 the [adapter][c375703] grouped chunks up to `PREFILL_CHUNK` tokens, with the same limit on total padded rows per group. Longer chunks ran separately. Two prompts of 1,500 tokens each improved only from 1.99 to 1.88 seconds. The [TTFT comparison][round3] from 2.92 to 1.39 seconds also included [parallel top-k selection][7c565e5]. The [full series of changes][round3] took TTFT from 12.2 seconds to 1.46 seconds at the same concurrency. These comparisons end at different revisions.

### Routing, attention and scheduling

On 2026-11-17, [router fusion and gate/up padding][f32639d] shipped together. The [QKV change][ea2e6a0] combined operations. A [separate change][1573ed6] kept QKV post-processing in FP32 and reduced KL divergence against the reference from 0.394 to 0.340 over four sequences of 128 decode steps. Lower KL means the model's predicted distribution was closer to the reference. [Measurements][r1]

[Grouping prompt tokens by expert][b85f4ab] cut 8,192-token prefill from 20.8 to 5.5 seconds. At 512 tokens, KL moved from 0.351 to 0.355, within the [observed noise][r1].

The same day's [active-row change][807f056] skipped padding in decode. The [top-k sampler][99cc25a] took about 1 ms in the adapter. Requests without top-k originally used vLLM's sampler. The [reported revision][head] used 1,024 candidates for them. At concurrency four, [output rose from 28.6 to 60.9 tokens/s][r1].

On 2026-11-19, the [new all-reduce][2104d70] took 34 µs for a padded row of 2,816 values. The [dense MLP][350a68c] also adopted bank-specific readers. At batch size one the [custom router][fd5a079] cut routing from 71 to 36 µs per layer and [replay from 17.7 to 16.7 ms][r2].

On 2026-11-21, batches of two to four still used `topk_router_gpt` at 69 to 72 µs per layer plus four reshape and type conversion operations. The [new router][7a3ccaf] took [54 to 68 µs per layer at batch sizes three and four][multirouter]. With the [deferred soft cap][8aa505e], the host still transformed all logits for log probabilities or vLLM host sampling. At concurrency one, [TPOT fell from 18.46 to 18.14 ms][softcap].

On 2026-11-23, [combined normalization and rotation][87f99ff] took 28 to 47 µs per layer. [Parallel top-k selection][7c565e5] brought the router at batch size 16 from 145 to 69 µs. The [attention change][0875726] increased the key chunk size subject to a [bounds check][4750c35]. The [output projection][1b4b150] wrote packed tiles directly. [Measurements][round3]

### Choosing reader cores

The [2026-11-19 traces][r2] showed that chip 1 was slower when both chips used chip 0's reader placement. [Swapping placements on 2026-11-21][placement] traced the difference to the sets of disabled cores. The initial gain was too small to keep.

On 2026-11-23 the [output head change][41ef565] reduced the time for the LM head operation on chip 1 from 2.41 to 1.68 ms. Applying [chip-specific placement to the experts][ed12310] reduced the time inside `model.decode` at batch size four from [23.21 to 22.78 ms][round3].

## Greedy decoding audit

On 2026-11-23, 89% of `py-spy` samples inside `decode_forward` with 16 concurrent requests included `LmHead.read`. That call also waited for the device, so the [samples][round3] could not isolate transfer time.

The 2026-11-25 [audit][audit] alternated three token selection methods on the [same revision][e87dbd9]. At batch size 16, reading all logits without the soft cap and using PyTorch `argmax` took 41.24 ms for the step. NumPy took 39.54 ms. [PyTorch selection alone][reassessment] took 2.518 ms on one CPU thread. The [device-assisted path][bf41a37] took 36.01 ms. All three methods chose the same token in 6,048 comparisons across requests and steps.

The [greedy reader][greedycode] requires [every active request][adaptercode] to use greedy decoding without log probabilities. Otherwise the entire batch returns full logits.

The serving results below combine greedy readback, [RoPE input reuse][9d2b250] and [smaller all-gathers][e87dbd9]. In the [microbenchmarks][reassessment], transfer time fell from 10.94 to 7.97 µs for three tiles and from 12.03 to 10.28 µs for six tiles.

The [audit][audit] used the chat endpoint, greedy decoding, 128 input and 128 output tokens, and the CPU governor set to `performance`. Each version started one server. The new version ran first, followed by the [previous version][f87908f]. Each point averages three seeds after one warmup.

| Concurrent requests | TPOT before (ms) | After (ms) | Output before (tokens/s) | After (tokens/s) |
| --: | --: | --: | --: | --: |
| 1 | 16.49 | 16.09 | 54.95 | 56.16 |
| 4 | 23.67 | 22.41 | 144.05 | 151.35 |
| 8 | 31.23 | 28.92 | 212.13 | 226.17 |
| 16 | 44.32 | 39.36 | 288.77 | 316.76 |

## Serving reliability

**Warmup.** A new prompt length could trigger compilation. Precompiling length buckets reduced mean end-to-end time for eight new lengths with one output token each from 3.4–4.9 to 1.17–1.37 seconds. A new number of expert chunks still cost [about 0.4 seconds][buckets] on first use.

**KV ownership.** vLLM originally paged only five global attention layers. The adapter kept the other 25 layers in 1,024-token ring buffers in device DRAM, one per slot. Prefix caching, chunked prefill and preemption could not cover all layers. After [moving all layers to vLLM][kv], a request reused a 6,144-token prefix and reached its first output in 323 ms for 256 new input tokens. There was no matching earlier measurement.

**Scheduling.** A new 8,192-token prompt could stall a response in progress. Running one 2,048-token prefill chunk before decode instead of two cut the longest pause from 3.38 to 1.72 seconds. TTFT for the arriving prompt moved from 6.53 to 6.56 seconds. [Three trials per setting][interleave]

**Trace allocation.** Replaying exported server inputs in order outside vLLM reproduced hangs and wrong outputs on the [old revision][2a525b3]. Replay overwrote buffers allocated after capture. [Allocating constants and decode inputs earlier][safety] and removing shape-cached `ttnn.all_reduce` semaphores from prefill fixed the reproduced failures.

**Greedy reader initialization.** Building the readback program on first use was too late. The [regression test][audit] failed on the old version. The fix built the program before trace capture. Server warmup already did so.

**Additional fixes.** Review found an out-of-bounds write in Q/K RoPE scratch space and a race when setting the PyTorch thread count. Q4_0 prefill switched to the decode router because `topk_router_gpt` omitted the distinct expert count needed for shared reads. A small KV pool could also leave an odd page table width. The [bounds fix][4750c35] allows 128-position reads only when the page count times block size is divisible by 128. [Investigation][round3]

## Options we did not adopt

- **BFP4 output head.** Before the custom kernels, the time inside `model.decode` for one request fell from 17.05 to 15.95 ms. KL got worse on all three seeds, averaging 0.4436 with BFP8 and 0.4572 with BFP4. [BFP8 stayed the default][round3], with BFP4 optional.
- **Alternative transfers.** Both `all_reduce_async` and `num_links=2` hung the device in [microbenchmarks][r2]. Combining two memory-bound reader kernels into one program also ran slower than running them in sequence.
- **Device sampling.** On 2026-11-21, overlapping host work with the next decode step promised only [an estimated 0.6 to 1 ms][sampling] per step at batch size one. It required a custom output head that kept per-core candidates and a device embedding. The experiment stopped at the estimate.

## Validation limits

The [2026-11-17][r1] and [2026-11-19][r2] checks used an FP32 reference. In the [2026-11-25 audit][audit], hashes of the full logits matched. For requests sent one at a time, all 128 responses matched the [previous version][f87908f] token for token. In batches of 16 concurrent chat requests, 78 of 80 responses matched that version. Concurrent raw-text tests varied even on repeats of the same build. Batch rounding can change outputs, so these results do not establish equivalence for every input.

The audit did not retest speed beyond about 300 token positions or repeat preemption tests. Code review of the [reported revision][head] raised two unconfirmed risks. [Batched prefill][groupcode] could create a shape missing from [single-request warmup][warmupcode]. The [router][routercode] could leave duplicate expert IDs if exponential underflow left fewer than k positive values. The cited records do not establish whether either case occurs on that revision. Both still need a device check.

These experiments did not isolate the cost of running tt-scope itself.

[oldtimer]: https://github.com/Stanley5249/tt-models/blob/342e751a47665fda8e52bf407cb13f7f544d10a1/scripts/bench/decode.py#L51-L68
[findings]: ../experiments/2026-11-19-tt-scope-findings.md
[breakdown]: ../../scripts/profile/trace_breakdown.py
[workload]: ../../scripts/profile/workload.py
[rawbatch]: ../experiments/2026-11-21-batched-expert-streams/decode-b4-before.txt
[reassessment]: ../experiments/2026-11-25-gemma4-decode-readback.md
[r1]: ../experiments/2026-11-17-decode-round-1/report.md
[r2]: ../experiments/2026-11-19-decode-round-2/report.md
[round3]: ../experiments/2026-11-23-decode-serving-round-3.md
[audit]: ../experiments/2026-11-25-decode-readback-audit.md
[stack]: ../experiments/2026-11-22-shared-stack.md
[buckets]: ../experiments/2026-11-21-prefill-length-buckets.md
[kv]: ../experiments/2026-11-21-hybrid-kv-cache.md
[interleave]: ../experiments/2026-11-21-decode-interleave.md
[safety]: ../experiments/2026-11-21-trace-safety.md
[sampling]: ../experiments/2026-11-21-device-sampling.md
[warmupcode]: https://github.com/Stanley5249/tt-models/blob/342e751a47665fda8e52bf407cb13f7f544d10a1/src/tt_models/models/gemma4/vllm_adapter.py#L457
[routercode]: https://github.com/Stanley5249/tt-models/blob/342e751a47665fda8e52bf407cb13f7f544d10a1/src/tt_models/models/gemma4/kernels/router_writer.cpp#L29
[groupcode]: https://github.com/Stanley5249/tt-models/blob/342e751a47665fda8e52bf407cb13f7f544d10a1/src/tt_models/models/gemma4/vllm_adapter.py#L350
[rawbatchafter]: ../experiments/2026-11-21-batched-expert-streams/decode-b4-after.txt
[batched]: ../experiments/2026-11-21-batched-expert-streams.md
[rawboundary]: ../experiments/2026-11-21-compact-boundaries-multi-row/decode-b4-main.txt
[rawboundaryafter]: ../experiments/2026-11-21-compact-boundaries-multi-row/decode-b4-compact.txt
[boundaries]: ../experiments/2026-11-21-compact-boundaries-multi-row.md
[shared]: ../experiments/2026-11-23-shared-expert-reads.md
[expertcheck]: https://github.com/Stanley5249/tt-models/blob/342e751a47665fda8e52bf407cb13f7f544d10a1/scripts/kernels/expert_stream_check.py#L82-L106
[multirouter]: ../experiments/2026-11-21-router-op-multi-row.md
[softcap]: ../experiments/2026-11-21-lazy-softcap.md
[head]: https://github.com/Stanley5249/tt-models/commit/342e751a47665fda8e52bf407cb13f7f544d10a1
[775e4ec]: https://github.com/Stanley5249/tt-models/commit/775e4ec
[0e65f24]: https://github.com/Stanley5249/tt-models/commit/0e65f24
[dab3331]: https://github.com/Stanley5249/tt-models/commit/dab3331
[333c5e8]: https://github.com/Stanley5249/tt-models/commit/333c5e8
[0499452]: https://github.com/Stanley5249/tt-models/commit/0499452
[c375703]: https://github.com/Stanley5249/tt-models/commit/c375703
[bf41a37]: https://github.com/Stanley5249/tt-models/commit/bf41a37
[f32639d]: https://github.com/Stanley5249/tt-models/commit/f32639d
[ea2e6a0]: https://github.com/Stanley5249/tt-models/commit/ea2e6a0
[1573ed6]: https://github.com/Stanley5249/tt-models/commit/1573ed6
[b85f4ab]: https://github.com/Stanley5249/tt-models/commit/b85f4ab
[807f056]: https://github.com/Stanley5249/tt-models/commit/807f056
[99cc25a]: https://github.com/Stanley5249/tt-models/commit/99cc25a
[2104d70]: https://github.com/Stanley5249/tt-models/commit/2104d70
[350a68c]: https://github.com/Stanley5249/tt-models/commit/350a68c
[fd5a079]: https://github.com/Stanley5249/tt-models/commit/fd5a079
[7a3ccaf]: https://github.com/Stanley5249/tt-models/commit/7a3ccaf
[8aa505e]: https://github.com/Stanley5249/tt-models/commit/8aa505e
[87f99ff]: https://github.com/Stanley5249/tt-models/commit/87f99ff
[7c565e5]: https://github.com/Stanley5249/tt-models/commit/7c565e5
[0875726]: https://github.com/Stanley5249/tt-models/commit/0875726
[4750c35]: https://github.com/Stanley5249/tt-models/commit/4750c35
[41ef565]: https://github.com/Stanley5249/tt-models/commit/41ef565
[ed12310]: https://github.com/Stanley5249/tt-models/commit/ed12310
[1b4b150]: https://github.com/Stanley5249/tt-models/commit/1b4b150
[9d2b250]: https://github.com/Stanley5249/tt-models/commit/9d2b250
[e87dbd9]: https://github.com/Stanley5249/tt-models/commit/e87dbd9
[f87908f]: https://github.com/Stanley5249/tt-models/commit/f87908f
[0d46091]: https://github.com/Stanley5249/tt-models/commit/0d46091
[2a525b3]: https://github.com/Stanley5249/tt-models/commit/2a525b3
[placement]: ../experiments/2026-11-21-per-chip-placement.md
[greedycode]: https://github.com/Stanley5249/tt-models/blob/342e751a47665fda8e52bf407cb13f7f544d10a1/src/tt_models/models/gemma4/lm_head.py#L226
[adaptercode]: https://github.com/Stanley5249/tt-models/blob/342e751a47665fda8e52bf407cb13f7f544d10a1/src/tt_models/models/gemma4/vllm_adapter.py#L400

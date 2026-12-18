# Experiments

Use the guides for current [Gemma 4](../serving.md) and [Qwen4](../qwen4.md) settings. Each record describes the build it tested. For a regression, start with the [validation suite](2026-12-13-validation-suite.md) and [request isolation investigation](2026-12-12-shared-serving.md). The [development loop](2026-12-14-dev-loop.md) shows where the suite spent its time and which changes helped. The [agent loop](2026-12-18-agent-loop.md) measures how fast agents test ideas with and without a process that keeps the card open. The [kernel tape](2026-12-18-kernel-tape.md) record tests finding a wrong op in lockstep and replaying one function, and where both mislead. The [kernel lab](2026-12-18-kernel-lab.md) record adds a hang report and an explanation of wrong outputs, and shows why blinded agents did not need them.

## Gemma 4

The [profiling report](../reports/README.md) explains how the early decoder changed. The [integration record](2026-11-29-gemma4-integration.md) shows which parts survived when the two implementations merged.

| Question | Evidence |
| --- | --- |
| Which checkpoint did we serve? | [Parent checkpoints](2026-12-05-gemma4-weight-sources.md), [memory budget](2026-11-17-weight-precision.md), [QAT-derived GPTQ](2026-12-05-xylolabs-bfp4.md) |
| Why do KL scores differ? | [BOS correction](2026-12-05-gemma4-accuracy-protocol.md), [early noise floor](2026-11-17-accuracy-noise-floor.md), [matched perturbations](2026-11-21-matched-noise.md), [HiFi3](2026-12-05-gemma4-numerics.md) |
| Did accuracy hold after integration? | [Batch size](2026-11-21-batch-path-accuracy.md), [GPQA baseline](2026-11-21-gpqa-baseline.md), [integration checks](2026-12-01-gemma4-accuracy.md) |
| Why keep BFP4 experts? | [Mixed precision](2026-11-21-bfp4-mixed-precision.md), [Q4_0 decode](2026-11-21-q4-decode-experts.md), [prefill cost](2026-11-21-q4-prefill-dequant.md), [dense weights](2026-11-21-q4-dense-weights.md) |
| Which timings can I compare? | [Matched stages](2026-11-23-results-summary.md), [Tenstorrent results](2026-11-19-official-comparison.md), [profiler limitations](2026-11-19-tt-scope-findings.md) |
| What sped up one request? | [First profile](2026-11-17-decode-round-1.md), [custom streams](2026-11-19-decode-round-2.md), [integrated profile](2026-12-01-gemma4-decode-profile.md), [failed fusion attempts](2026-12-01-gemma4-ff-fusion.md) |
| What sped up a batch? | [Expert streams](2026-11-21-batched-expert-streams.md), [router](2026-11-21-router-op-multi-row.md), [compact layouts](2026-11-21-compact-boundaries-multi-row.md), [core placement](2026-11-21-per-chip-placement.md), [reads in flight](2026-12-17-gemma4-read-depth.md) |
| How did we reach 16 users? | [Shared reads](2026-11-23-shared-expert-reads.md), [serving changes](2026-11-23-decode-serving-round-3.md), [greedy scaling](2026-12-01-gemma4-serving.md) |
| When can we avoid reading every logit? | [Candidate scores](2026-11-21-lazy-softcap.md), [device sampling](2026-11-21-device-sampling.md), [greedy readback](2026-11-25-gemma4-decode-readback.md), [audit](2026-11-25-decode-readback-audit.md) |
| Why did repeated requests differ? | [Initial failures](2026-11-21-serving-investigation.md), [trace buffers](2026-11-21-trace-safety.md), [cache ownership](2026-11-21-hybrid-kv-cache.md), [serving results](2026-11-21-serving-backend.md) |
| What reduced prefill time? | [Expert padding](2026-11-21-one-tile-expert-chunks.md), [compilation](2026-11-21-prefill-length-buckets.md), [chip transfers](2026-12-05-gemma4-prefill-reduce.md), [replicated MLP](2026-12-05-gemma4-prefill-mlp-replica.md) |
| Why do active streams pause? | [Chunk size](2026-11-21-decode-interleave.md), [per-request threshold](2026-12-05-gemma4-mixed-steps.md) |
| Which frontend handles tool calls? | [Live Pi session](2026-11-19-pi-agent-validation.md), [forced calls](2026-11-21-tool-choice.md), [Python and Rust](2026-12-05-gemma4-serving-frontend.md) |
| What changed in the runtime? | [Package migration](2026-11-22-repo-restructure.md), [TTNN upgrade](2026-11-22-shared-stack.md), [backend migration](2026-12-05-vllm-tenstorrent-backend.md), [sampler choice](2026-12-05-vllm-cpu-sampler.md) |

## Qwen4 optimization rounds

The [device decoder](2026-12-08-qwen4-consolidation.md) replaced the hybrid model. The first three rows below cover that transition. The remaining rows follow the numbered serving rounds.

| Question | Evidence |
| --- | --- |
| What ran on the host? | [First server](2026-12-08-qwen4-n300d.md), [resident blocks](2026-12-08-qwen4-device-block.md), [fused kernels](2026-12-08-qwen4-fused-kernels.md), [launch costs](2026-12-08-qwen4-residual-injection.md) |
| Why did draft verification diverge? | [Trace probes](2026-12-08-qwen4-traced-serving.md), [ordered updates](2026-12-08-qwen4-ordered-verification.md) |
| How did requests share the device? | [Prefill passes](2026-12-08-qwen4-prefill-passes.md), [batched decode](2026-12-08-qwen4-batched-decode.md) |
| What delayed Pi requests? | [1. Agent workload](2026-12-09-qwen4-agentic-serving.md), [2. Snapshot reuse](2026-12-09-qwen4-agent-serving-round-2.md), [3. Host verification](2026-12-09-qwen4-serving-round-3.md) |
| What limited decode speed? | [4. Step costs](2026-12-09-qwen4-decode-bounds.md), [5. Fewer programs](2026-12-09-qwen4-round-5.md), [6. Shorter turns](2026-12-09-qwen4-round-6.md) |
| What fit in memory? | [7. Sparse prefill](2026-12-10-qwen4-round-7.md), [8. Tracing and chunks](2026-12-10-qwen4-round-8.md), [9. Smaller KV entries](2026-12-11-qwen4-round-9.md) |
| What limited prefill speed? | [10. Sparse attention](2026-12-12-qwen4-round-10.md), [11. Work outside attention](2026-12-12-qwen4-round-11.md) |

## Inkling 2 Mini

| Question | Evidence |
| --- | --- |
| How did the model come to the device? | [First device version](2026-12-16-inkling2-device.md) |
| Is the served model fast and good enough for live agents? | [Serving](2026-12-17-inkling2-serving.md) |
| What limits decode, and why were the drafts wrong? | [Decode](2026-12-17-inkling2-decode.md) |

## Compare measurements

**Gemma 4.** Check the reference checkpoint and whether each segment starts with a beginning-of-sequence token (BOS). [Gemma 4 runs before December 5, 2026](2026-11-17-accuracy-noise-floor.md) omitted BOS. Scores varied by 0.04 to 0.07 KL across seeds, and BF16 arithmetic alone cost 0.35. The [corrected protocol](2026-12-05-gemma4-accuracy-protocol.md) measured about 0.02 KL of spread across three seeds.

For a same-checkpoint comparison, use teacher-forced decode against the FP32 Hugging Face reference. Report the mean of at least three seeds. Seed 0 uses unchanged embeddings. Other seeds add relative noise of 2^-9. The [checkpoint study](2026-12-05-gemma4-weight-sources.md) also compared different parents against a common reference.

**Qwen4.** The [KL script](../../scripts/accuracy/qwen4_kl.py) computes reference logits in FP32 from the BF16 checkpoint. Use identical reference files and step widths for both builds. Device logits repeat exactly when numerics stay the same. Changing width moved mean KL by up to 0.008 in the [validation suite](2026-12-13-validation-suite.md#the-kl-gate).

**Timing.** Check that `powerprofilesctl get` reports `performance` for both runs. The CPU governor alone cannot tell you the active profile. For example, the [MLP replica run](2026-12-05-gemma4-prefill-mlp-replica.md) reported a `powersave` governor with a `performance` energy preference.

After a December 7 upgrade, the test host booted into `balanced` until December 14. Rerun December 8 to 13 baselines before comparing them with new timings. Match replay order too. During suite development we saw about 1% variation on fresh servers, but the second Pi replay on one server ran about 6% faster than the first and third.

## Record a decision

Saved results omit local output paths. A model or tokenizer ID followed by `@revision` identifies the Hugging Face snapshot used in the run.

Keep one record per decision in `YYYY-MM-DD-short-topic.md`, dated when you made the decision. Write a record when a result changes a future choice or a failure is worth reproducing. Leave routine passes in CI.

Open with the result and the conditions that affect how readers should interpret it. Distinguish what you measured from what you think caused it.

Explain what you tested and why you kept or rejected the change. Use headings for questions readers may return to and tables for values they need to compare. Link supporting files where you discuss them. Add a matching directory only when a reader needs those files.

If a later experiment changes the conclusion, link the two records in both directions. Explain what changed beside the original conclusion. Preserve the original measurements and conditions.

For a removed script, give the last commit that contains it and its path at that revision. Read it with `git show <commit>:<path>`. Link to tracked evidence. Commands that read generated inputs must show how to create them.

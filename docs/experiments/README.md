# Experiments

For Gemma 4, start with the [integration checks](2026-11-29-gemma4-integration.md). The [optimization reports](../reports/README.md) explain earlier profiling work. The [validation suite](2026-12-13-validation-suite.md) explains which regressions each check catches.

## Qwen4 optimization rounds

Start with the [device decoder](2026-12-08-qwen4-consolidation.md), then follow the question you need to answer.

- How did serving change? Follow [agent requests](2026-12-09-qwen4-agentic-serving.md), [snapshot reuse](2026-12-09-qwen4-agent-serving-round-2.md) and [host verification](2026-12-09-qwen4-serving-round-3.md).
- What limits decode speed? Compare the [cost per step](2026-12-09-qwen4-decode-bounds.md) with [fewer programs per layer](2026-12-09-qwen4-round-5.md) and [shorter agent turns](2026-12-09-qwen4-round-6.md).
- What fits in memory? Follow [sparse prefill](2026-12-10-qwen4-round-7.md), [traced chunks](2026-12-10-qwen4-round-8.md) and [smaller KV entries](2026-12-11-qwen4-round-9.md).
- Where does prefill spend time? Compare [QSA and attention](2026-12-12-qwen4-round-10.md) with [work outside QSA](2026-12-12-qwen4-round-11.md).

## Record a decision

Saved results omit local output paths. A model or tokenizer ID followed by `@revision` identifies the Hugging Face snapshot used in the run.

Keep one record per decision in `YYYY-MM-DD-short-topic.md`, dated when you made the decision. Write a record when a result changes a future choice or a failure is worth reproducing. Leave routine passes in CI.

Use **Question**, **Setup**, **Result** and **Decision** as a starting point. Short records can use paragraphs. Use headings and tables for longer comparisons. Link supporting files where you discuss them. Add a matching directory only when a reader needs those files.

If a later experiment changes the conclusion, link back from a new record. Keep the original measurements and conditions intact.

Scripts that only served one experiment are removed from `scripts/`; the doc names the commit where they last existed (`git show <commit>:<path>`). Link to tracked evidence. Commands that read generated inputs must show how to create them.

## Compare measurements

- Decode accuracy is teacher-forced against the fp32 HF reference of the same checkpoint, with segments that start with BOS. A comparison uses 3 seeds or more (seed 0 plain, others with 2^-9 embedding noise) and the mean; three seeds of one build spread about 0.02 KL. Records before 2026-12-05 had no BOS, so their seeds moved 0.04-0.07 and BF16 arithmetic alone cost 0.35 ([accuracy protocol](2026-12-05-gemma4-accuracy-protocol.md), [noise floor](2026-11-17-accuracy-noise-floor.md)).
- Qwen4 accuracy is the teacher-forced KL against the BF16 checkpoint's FP32-compute logits (`scripts/accuracy/qwen4_kl.py`). The device is deterministic, so a change that keeps the numerics repeats the device logits exactly; changing the step width moves the mean KL by up to 0.008 ([validation suite](2026-12-13-validation-suite.md)).
- Timing changes are judged against a baseline run with the CPU governor at `performance`. A Pi replay repeats within about 1% from a fresh server, but the second replay on one server runs about 6% faster than the first and third, so compare runs at the same position.

# Experiments

One file per decision, named `YYYY-MM-DD-short-topic.md` after the day the decision was made. Write the result in Markdown. Add a matching folder only for small files needed to check the decision or reproduce a regression. Keep measured results and their conditions in the experiment record. Reports can cite selected results. README and serving docs link to the records.

For the integrated Gemma 4 backend, start with [the integration record](2026-11-29-gemma4-integration.md). For Qwen4, start with [the consolidation record](2026-12-08-qwen4-consolidation.md), then [round 11](2026-12-12-qwen4-round-11.md), the latest optimization round, which links back to the earlier rounds. [The validation suite record](2026-12-13-validation-suite.md) explains how changes are checked now. For the earlier profiling work, start with [the optimization reports](../reports/README.md).

Saved results omit local output paths. A model or tokenizer ID followed by `@revision` identifies the Hugging Face snapshot used in the run.

## Record a decision

    # Title

    **Question.** What was unknown, and why it mattered.

    **Setup.** Commit(s), machine state, and the exact command, usually `scripts/suite.py` with a baseline.

    **Result.** The numbers, with run-to-run noise where it matters.

    **Decision.** Kept, rejected or deferred, and why.

    **Data.** `<same-name folder>/` or none.

A doc is a record of its day. When a later change makes one obsolete, add a new doc that links back rather than editing the old numbers. Scripts that only served one experiment are removed from `scripts/`; the doc names the commit where they last existed (`git show <commit>:<path>`). Link to tracked evidence. Commands that read generated inputs must show how to create them.

The measurement rules every doc follows:

- Decode accuracy is teacher-forced against the fp32 HF reference of the same checkpoint, with segments that start with BOS. A comparison uses 3 seeds or more (seed 0 plain, others with 2^-9 embedding noise) and the mean; three seeds of one build spread about 0.02 KL. Records before 2026-12-05 had no BOS, so their seeds moved 0.04-0.07 and BF16 arithmetic alone cost 0.35 ([accuracy protocol](2026-12-05-gemma4-accuracy-protocol.md), [noise floor](2026-11-17-accuracy-noise-floor.md)).
- Qwen4 accuracy is the teacher-forced KL against the BF16 checkpoint's FP32-compute logits (`scripts/accuracy/qwen4_kl.py`). The device is deterministic, so a change that keeps the numerics repeats the device logits exactly; changing the step width moves the mean KL by up to 0.008 ([validation suite](2026-12-13-validation-suite.md)).
- Timing changes are judged against a baseline run with the CPU governor at `performance`. A Pi replay repeats within about 1% from a fresh server, but the second replay on one server runs about 6% faster than the first and third, so compare runs at the same position.

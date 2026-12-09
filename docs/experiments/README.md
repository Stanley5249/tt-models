# Experiments

One file per decision, named `YYYY-MM-DD-short-topic.md` after the day the decision was made. Data the doc cites sits in the folder of the same name. Keep measured results and their conditions in the experiment record. Reports can cite selected results. README and serving docs link to the records.

For the integrated Gemma 4 backend, start with [the integration record](2026-11-29-gemma4-integration.md). For Qwen4, start with [the consolidation record](2026-12-08-qwen4-consolidation.md), then the [agentic serving](2026-12-09-qwen4-agentic-serving.md), [round 2](2026-12-09-qwen4-agent-serving-round-2.md) [round 3](2026-12-09-qwen4-serving-round-3.md), [decode bounds](2026-12-09-qwen4-decode-bounds.md), [round 5](2026-12-09-qwen4-round-5.md), [round 6](2026-12-09-qwen4-round-6.md), [round 7](2026-12-10-qwen4-round-7.md) and [round 8](2026-12-10-qwen4-round-8.md) records. For the earlier profiling work, start with [the optimization reports](../reports/README.md).

## Record a decision

    # Title

    **Question.** What was unknown, and why it mattered.

    **Setup.** Commit(s), machine state, and the exact command.

    **Result.** The numbers, with run-to-run noise where it matters.

    **Decision.** Kept, rejected or deferred, and why.

    **Data.** `<same-name folder>/` or none.

A doc is a record of its day. When a later change makes one obsolete, add a new doc that links back rather than editing the old numbers. Scripts that only served one experiment are removed from `scripts/`; the doc names the commit where they last existed (`git show <commit>:<path>`). Reports kept in a data folder cite script and result paths as they were at their commit.

The measurement rules every doc follows:

- Decode accuracy is teacher-forced against the fp32 HF reference of the same checkpoint, with segments that start with BOS. A comparison uses 3 seeds or more (seed 0 plain, others with 2^-9 embedding noise) and the mean; three seeds of one build spread about 0.02 KL. Records before 2026-12-05 had no BOS, so their seeds moved 0.04-0.07 and BF16 arithmetic alone cost 0.35 ([accuracy protocol](2026-12-05-gemma4-accuracy-protocol.md), [noise floor](2026-11-17-accuracy-noise-floor.md)).
- Timing changes are judged against a baseline run with the CPU governor at `performance`.

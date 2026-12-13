# Gemma 4 reports

Start with [how profiling changed Gemma 4 inference](gemma4-optimization-with-tt-scope.md). The [appendix](gemma4-optimization-with-tt-scope-appendix.md) gives the measurement conditions, checks and limits. The [glossary](../glossary.md) explains inference and timing terms.

## Writing reports

Write in plain English for readers who know computer science but are new to inference. Introduce a term where readers first need it. Add it to the glossary when the distinction helps across reports. Use names from the code or the cited experiment. Describe a one-off technique in ordinary words.

Explain what the original code did, how you found the cost and why the change helped. Choose the structure that makes the comparison easy to follow. Link each result to its [experiment](../experiments/README.md) and the relevant code. Pin historical code links to the measured revision.

Name the timer and batch size. Prefer measurements without profiling for speed claims. Show the effect on users when serving data exists. Keep any condition that changes the conclusion beside the result, especially when several changes shipped together. Compare like runs and never add gains from different setups.

Keep dates, revisions, secondary measurements, rejected attempts and validation limits in the appendix. Preserve the original data and decisions in dated experiment records.

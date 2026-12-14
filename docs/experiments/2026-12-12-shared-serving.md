# Shared N300 serving code and request isolation

Compared `c6ccffd` with `5d991d5` on the same N300d using vllm-tenstorrent `09ac209`. We held the candidate back after two SIGBUS exits. The [validation suite](2026-12-13-validation-suite.md#isolation) later scored the Apollo divergence as a near-tie within the isolation tolerance. The shared runtime reached `main` through `refactor/completion` after further checks.

## Scope

Qwen4 no longer imports Gemma 4 implementation modules. Both models use `tt_models.common` for checkpoint indexing, weight loading, mesh setup, placement, projection, routing, expert execution and sampling programs. Gemma reads individual tensors into memory while Qwen maps them read-only. Attention layouts, recurrent state and serving policies remain separate. The regression runner now exits nonzero on failed clients and preserves logs on timeout.

Tracked Python, C++, headers and the justfile outside `docs/` went from 26,722 to 26,628 physical lines, including tests and benchmarks. The change removed 94 lines net (0.35%). Most shared kernels already had a single implementation under Gemma 4. Moving them clarified ownership. A scan for identical six-line blocks after stripping blank lines, comments and indentation flagged 442 lines of potential repetition in the remaining code. This scan misses similar code with different names or logic. Further consolidation toward 50% would require combining distinct algorithms or cutting coverage.

## Isolation

With three drafts and four lanes, a short prompt can run in groups of eight tokens alone and four in a batch. Varying the group size on a single lane reproduced the first differences after 15 matching tokens on the colors prompt and 14 on the Python prompt. At a fixed shape, replacing padding with real neighbors left lane zero's three highest scores and token IDs identical for the first 20 outputs on all four prompts with two and four lanes. This does not rule out interference in other cases. The standalone probe did not reproduce the earlier Apollo divergence.

Two scheduler changes remain outside the candidate, kept as the tag `archive/qwen4-shared-serving`.

- Grouping short prompts consistently (`a33a812`) passed the first suite. One Python request diverged after 14 tokens on a repeat. Switching a four-lane prompt to one lane for its final partial step and then back to four for decode reproduced that failure without any neighbors.
- Retaining the graph shape through partial steps (`efeaa52`) passed five consecutive 16-token checks. Later tokens could still differ. The engine exited during 112K retrieval after roughly 14 minutes of mixed traffic. The server reported an HTTP 500 and EngineDeadError. The cause is unknown. The card reopened without a reset. Four solo prompts of 30–36 tokens took 268–302 ms for one token versus 105–126 ms on the original server and 105–125 ms on the candidate (one warmup then median of three). This exceeds the 3% latency budget.

## Performance

Three pairs of Pi replays per build used the default four-lane server in fix-bug then explain order. Median overall throughput in tokens/s includes the first run. Prompt lengths, output lengths and tool-call retention matched for every paired request. The candidate measurements followed a host reboot. The small improvements fall short of the 10% target and may reflect run variation.

| Build                           | fix-bug | explain |
| ------------------------------- | ------: | ------: |
| Original `c6ccffd`              |    82.5 |    85.0 |
| Shared runtime `5d991d5`        |    83.5 |    85.4 |
| Short prompt grouping `a33a812` |    84.0 |    85.1 |
| Fixed prompt shape `efeaa52`    |    83.3 |    85.0 |

The host now compares int32 prefixes directly and reuses unchanged step metadata. At 163,840 tokens a CPU microbenchmark measured 5.99 ms for the former list conversions and comparison and 0.023 ms for the new comparison and tail conversion. Neither replay reached that context.

Gemma 4 produced identical tokens in 100 fed and chained decode steps at batches 1 and 4. Mean step time changed by −0.4% to +2.6%, comparing one baseline with the median of three runs on the refactor. Only one baseline was available, so the 3% bound remains provisional. Qwen4's width-four KL divergence from the short BF16 reference was 0.06482 over 337 positions, matching round 10 at the reported precision.

## Validation and blockers

The shared implementation passed 46 device tests during development. On `5d991d5`, `serve_check.py --model qwen4 raw arrival cancel prefix seeded isolation` passed every check except isolation. The colors, Python and Apollo requests diverged after 15, 14 and 2 tokens respectively. The original [round 11](2026-12-12-qwen4-round-11.md) suite also failed isolation. The comparison threshold remains 16 tokens.

The full quality measurements below belong to the first scheduler experiment (`a33a812`) only. It matched round 11 on MATH (23/24 on each of three seeds), coding (9/10), tools (6/6) and retrieval (143/144 facts at both 32K and 112K, with 16/18 and 17/18 chains). A 159,066-token prompt scored 48/48 facts and 6/6 chains on seed zero. A concurrent 32K prefill took 26.05 s to first token and slowed the active stream from 45.1 to 2.15 steps/s.

A host shutdown interrupted the first candidate replay. After reboot, the candidate hit SIGBUS during TTNN prefill warmup. A retry completed the six replays and then hit SIGBUS during retrieval in linear attention. The client received HTTP 500. The N300 device node became inaccessible to this account during the run. A control using the original source detected no chips. These observations do not establish a cause. The candidate did not finish the 30-minute mixed run, three-seed quality checks or 160K, 192K and 256K probes.

Our next check at the time was to compare warmup and one 32K retrieval with fault logging. The engine failures and early Apollo divergence still needed investigation before longer runs.

# Serving Inkling 2 Mini to coding agents

2026-12-17, checkpoint `5703cc`, one N300d, branch `feat/inkling2-serving` at `4a681c7`, with later fixes that leave the speed alone. Earlier records measured [the first device version](2026-12-16-inkling2-device.md) and [decode alone](2026-12-17-inkling2-decode.md). This one asks whether the served model is fast and good enough for live agents.

| Goal for one agent               | Goal             | Measured                                |
| -------------------------------- | ---------------- | --------------------------------------- |
| Context of a request             | 256K             | 240K with answers, 252K timed           |
| Output over the time of requests | 100 tok/s        | 114.0 tok/s                             |
| Decode                           | 150 tok/s        | 117 tok/s                               |
| Quality                          | As the reference | [No loss that we can measure](#quality) |

We do not expect this design to reach the decode goal. Without any gap between programs it would reach [about 160 tok/s](#why-is-it-slower-than-gemma-4-and-qwen4), and real programs have gaps.

## Live Pi agents

[pi_tasks.py](../../scripts/serve/pi_tasks.py) gives each agent a small repository and a task, such as finding the bugs in a scheduler. Checks that the agent never sees decide whether it passed. Pi ran with temperature 1 and medium thinking, except for one column.

|  | One agent, old drafts | One agent | One agent, low thinking | Four agents, old drafts | Four agents |
| --- | --: | --: | --: | --: | --: |
| Tasks passed | 12 of 12 | 10 of 12 | 8 of 12 | 9 of 12 | 31 of 36 |
| Output over the time of requests, per agent | 89.0 tok/s | 110.6 tok/s | 117.3 tok/s | 43.7 tok/s | 47.2 tok/s |
| Decode, per agent | 92.1 tok/s | 115.1 tok/s | 122.5 tok/s | 44.6 tok/s | 48.2 tok/s |
| All agents together |  |  |  | 142 tok/s | 171 tok/s |
| First token, mean | 0.52 s | 0.61 s | 0.36 s | 0.59 s | 0.59 s |
| Task with its tools, median | 82 s | 54 s | 31 s | 189 s | 183 s |
| Task with its tools, mean | 146 s | 150 s | 69 s | 224 s | 264 s |

"Old drafts" is the version before [the fix of the drafter](2026-12-17-inkling2-decode.md#the-drafts-that-survive). The fix cannot change what the model writes on average, because the sampler draws from the target's distribution either way. With twelve tasks, 10 and 12 passes are the same result within chance. Low thinking is faster, but it failed both hard tasks in both rounds.

The length of the reasoning varies far more between runs than our speed does, so compare the medians and not the means. All failures come from the two hardest of the six tasks:

- The expression task asks for a power operator. The agent forgets that `0 ** -1` raises an error or that a root of a negative number is complex.
- In the scheduler task the model sometimes reasons in circles. One answer reached Pi's limit of 32,768 tokens after 324 s.

The goals at the top use a later run of one agent, after [the drafter's tables moved into memory](2026-12-17-inkling2-decode.md#the-drafts-that-survive): 10 of 12 tasks passed, with 114.0 tok/s over the time of requests and 117.4 tok/s in decode. The agent wrote other text than in the table, so do not read the 3% as the gain of that change.

The task time includes the tools. One script of an agent looped forever, so the runner now stops a process after 60 s of CPU time.

## Quality

### Likelihood of real text

If BFP4 experts damaged the model, it would predict real text worse than the [CPU reference](../../src/tt_models/models/inkling2/reference.py). We scored the same four texts of 1,536 tokens with both.

| Text                  | Reference, nats per token | Device | Difference, with its standard error |
| --------------------- | ------------------------: | -----: | ----------------------------------: |
| Pi session, explain   |                     2.125 |  2.104 |                      -0.021 ± 0.029 |
| Pi session, feature   |                     2.228 |  2.181 |                      -0.047 ± 0.030 |
| Pi session, fix a bug |                     1.902 |  1.883 |                      -0.019 ± 0.034 |
| Documentation         |                     1.761 |  1.766 |                      +0.005 ± 0.006 |

The device is no worse, and the entropy of its predictions matches within 0.015 nats.

### The model amplifies rounding

The distributions still differ from the reference, with a KL of 0.26 to 0.36 on the Pi texts and 0.02 on the documentation. Two experiments say that most of this is the model's sensitivity and not a fault of ours.

- We rounded only the experts of the CPU reference. BFP4, with a weight error of 11%, gives a KL of 0.21 to 0.22 on the first two texts. BFP8, with an error of 0.7%, still gives 0.09 to 0.13.
- We cut the same prompt into different passes on the device. The math is the same, but sums run in another order. All five cuts are equally far from the reference (0.24 to 0.26 on the first text), and they differ from each other by 0.15 to 0.18.

In the CPU test with BFP4 the median KL is below 0.02, so a few positions cause most of it. A small change there can select other experts, and three passes through the same layers amplify it.

In practice, greedy text can change when a prefix comes from the cache or when other requests join. The prefix test of the [request checks](../../tests/serve/test_serve.py) fails for this reason: the cached and the fresh answer agree on 4 of 48 tokens. It is not a leak between requests. Steps that verify drafts give the same probabilities as a pass over the same tokens, with a mean distance of 0.008, if the prompt before them was cut the same way.

### Benchmark

[quality.py](../../scripts/serve/quality.py) with three seeds. Qwen4's column comes from [its record](2026-12-14-dev-loop.md), so it compares two models and not two versions of one.

| Check                        | Inkling 2 Mini |      Qwen4 |
| ---------------------------- | -------------: | ---------: |
| Facts in 32K of a novel      |     143 of 144 | 143 of 144 |
| Chains of assignments in 32K |       17 of 18 |   16 of 18 |
| Facts in 112K                |     144 of 144 | 143 of 144 |
| Chains in 112K               |       17 of 18 |   17 of 18 |
| Facts in 240K                |       87 of 96 |            |
| Chains in 240K               |       11 of 12 |            |
| MATH-500 level 5             |       71 of 72 |   68 of 72 |
| Coding                       |       10 of 10 |    9 of 10 |
| Tool calls                   |         5 of 6 |     6 of 6 |

The server read the 238,000 tokens in 235 s, and each of the 53 later questions took about 3 s. The tool check lost its point to a haiku: the model thought for longer than the 1,024 tokens that the check allows. In eight more runs it never called a wrong tool.

### Request checks

The [checks for a running server](../../tests/serve) found a bug that agents never hit. Requests with logprobs, penalties or a grammar stopped the engine, because the model returned logits for the padded vocabulary. The fix had a second part: the head's program for all logits was compiled after the traces were recorded, and a replay can overwrite such a program. [A test](../../tests/test_inkling2_engine.py) now checks that serving compiles nothing new. After that 15 of 16 checks pass: isolation among 16 requests, arrival of a long prompt, cancelling, seeds, tool choice and Pi with and without thinking. The one that fails is the prefix test above.

## More requests

Clients that write different programs at temperature 1, 500 tokens each, with a server for 16 requests. Both rounds agree within 2%.

| Requests |     Each | All together |
| -------: | -------: | -----------: |
|        1 | 92 tok/s |     90 tok/s |
|        2 | 60 tok/s |    114 tok/s |
|        4 | 43 tok/s |    162 tok/s |
|        8 | 23 tok/s |    180 tok/s |
|       16 | 15 tok/s |    234 tok/s |

We expected more from 16 requests, because a step of 16 rows took 40 to 46 ms in our benchmark. The server needed 69 ms per round, and a profile showed 65 ms of it on the device and 3 ms in vLLM and the sampler. The benchmark was wrong. It gave all requests the same text, so they shared experts. With a text of its own for each request, the same steps take longer:

| Requests and rows of each | Same text | Own text |
| ------------------------- | --------: | -------: |
| 1 x 8                     |     32 ms |    32 ms |
| 2 x 8                     |     38 ms |    49 ms |
| 4 x 4                     |     36 ms |    54 ms |
| 8 x 1                     |     26 ms |    43 ms |
| 16 x 1                    |     40 ms |    67 ms |

The experts take half of the step with 16 requests, 33 of 67 ms, because few rows agree on an expert.

Requests beyond four run without drafts. One draft each for eight requests would give about 187 instead of 180 tok/s: a step of 8 x 2 takes 59 ms, the drafter needs two runs of 6 ms, the host about 5 ms, and the target keeps 1.8 tokens. We did not build it for 4%.

## One hang that we cannot explain

The first run with four agents stopped after 92 seconds. A [later stall](2026-12-20-model-integration.md#where-inkling-stopped) left both chips readable and had [a cause that we fixed](2026-12-20-multicast-hang.md). The following retries of the first workload and related stress tests all finished:

| Load after the hang                                                 |   Time |    Requests |
| ------------------------------------------------------------------- | -----: | ----------: |
| The same four agents and tasks                                      | 11 min |          89 |
| Random prompts of 3 to 3,000 words, short and long answers, cancels | 60 min |       3,288 |
| The same load with another build of TTNN                            | 34 min | not counted |
| Four agents, two more rounds of the tasks                           | 33 min |         223 |

The call stacks of the first chip show where it stood. All 18 cores that sum the output of the experts waited for the other half of the sum, which comes from the second chip. That chip had started the same program, because its gateway had reported ready, but none of its 18 partial sums arrived. Both Ethernet links were up, without retraining or lost words.

The host could not reach the second chip either. The same request works while a healthy server holds the card, so the chip did more than wait for a semaphore. We suspect its NoC or its Ethernet firmware, but we reset the card without seeing more.

If it happens again, save the call stacks before the reset. `tt-triage` fails when the second chip does not answer, unless device discovery skips remote chips (`discover_remote_devices` in `tt_umd`). The server now stops by itself when the device makes no progress for 30 seconds. We checked that with a timeout of 4 ms: the request got an error, and the server exited and released the card.

## Why is it slower than Gemma 4 and Qwen4?

All three models read the weights of eight experts per token and layer. Inkling's experts are larger, and the looped layers visit them more often.

|  | Gemma 4 | Qwen4 | Inkling 2 Mini |
| --- | --: | --: | --: |
| Passes through experts per token | 30 | 40 | 48 |
| One expert in BFP4, per chip | 1.67 MB | 0.88 MB | 2.24 MB |
| Reads for one token, per chip | 401 MB | 283 MB | 860 MB |
| The same at 243 GB/s | 1.7 ms | 1.2 ms | 3.5 ms |
| Decode of one request | 10.0 ms per token, no drafts | 25 ms per round of 4 rows | 34.5 ms per round of up to 8 rows |
| Tokens per round | 1 | about 3 | 4.2 |
| Output | 100 tok/s | 100 tok/s | 120 tok/s |

So Inkling needs twice the expert reads of Gemma 4 for a token, and three times those of Qwen4. Drafts make up for it. Rows of one step share experts, so a step of eight rows reads 32 experts per visit instead of 64.

A step of eight rows needs 21.4 ms if every program ran at the speed of its math or its reads, without gaps. The drafter and the host add 5.2 ms. At 4.2 tokens per round this gives 158 tok/s. We are at 120. Three ways could close the gap, and none of them is done:

- **Fewer bytes.** Experts in BFP2 would halve the reads, but they ruin the model. Their weight error is 44%, against 11% for BFP4. In the CPU reference the loss on the documentation rises by 0.32 ± 0.04 nats per token, and the KL on a Pi text is 1.3. With BFP2 for the gate and up projections only, the loss still rises by 0.11 ± 0.03.
- **Better drafts.** The target keeps about 80% of the drafts at every position. At 90% a round would give about 5.5 tokens.
- **Shorter programs.** A visit runs about ten programs. Starting and ending them costs more than the reads save when two of them [overlap](2026-12-17-inkling2-decode.md#what-did-not-help).

Pi sessions with one agent reach less than the recorded prompts, 117 and not 120 tok/s, because their context grows and long reasoning is harder to draft.

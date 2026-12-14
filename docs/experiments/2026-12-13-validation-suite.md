# Choosing a validation tier and checking request isolation

A full Qwen4 check took about 30 minutes, and each round had its own server scripts. We replaced them with one suite. The quick tier took 145 s on Qwen4. The full tier kept the longer quality and retrieval checks.

N300d, vllm-tenstorrent `09ac209`. The baseline is `main` at `c6ccffd`, run through a worktree with `--src`. The candidate is `refactor/completion`, which starts from the shared runtime of the [shared-serving record](2026-12-12-shared-serving.md) at `7c664e1`. The KL texts are the four short texts and the 6K text of [round 10](2026-12-12-qwen4-round-10.md), now in `cache/qwen4-kl/`. See the [saved runs](2026-12-13-validation-suite/).

## Turnaround

| Check | Before | After |
| --- | --- | --- |
| Numerics of a refactor | KL script by hand, BF16 KV by default | `suite.py kl`, serving types, logits compared, 19-37 s |
| Routine Qwen4 change | regression suite, 25 min, plus server scripts | `suite.py quick`, 145 s |
| Routine Gemma 4 change | KL, decode bench and lifecycle checks by hand | `suite.py quick --model gemma4`, 131 s |
| Merge gate | regression suite plus replays and long context by hand | `suite.py full`, 26 min |
| Device tests | 170 s | 168 s |

The Qwen4 quick tier on `035b1b1` spent 28 s on the KL of four short texts at width 4, 28 s starting the server with a warm kernel cache, 38 s on the lifecycle checks, 49 s on one Pi fix-bug replay and 2 s stopping the server.

Its first runs waited 120 s more on the stop, because the unreaped `just` process stayed in the session's process list as a zombie. A worktree at another path misses the JIT cache, so its first KL run takes 69 s and its server start 75 s.

The full tier spends 17 minutes of its 26 on quality. Sharing one mesh per test module saved nothing, because the Gemma 4 model tests spend about 8 s each building a model and keep their own mesh.

## The KL gate

The device is deterministic. The width-4 KL of the short texts was 0.064820 in the shared-serving record and in every run today on both builds, and the two builds' device logits had a KL of exactly 0 between them. A change meant to keep the numerics either repeats the logits bit for bit or shows a nonzero KL, with no noise to separate. Gemma 4 behaves the same, and both builds repeated every KL row and every decoded token.

For changes that do move the numerics, the step width sets the scale:

| Text                 | Width 1 | Width 2 | Width 4 | Width 8 |
| -------------------- | ------: | ------: | ------: | ------: |
| Short, 337 positions |  0.0682 |  0.0690 |  0.0648 |  0.0727 |
| Long, 511 positions  |  0.0379 |         |  0.0374 |  0.0387 |

Between widths 1 and 4 the per-position KL averaged 0.006 to 0.016, with a p99 of 0.07 to 0.18 ([width-noise.txt](2026-12-13-validation-suite/width-noise.txt), from the `--save` logits of each width). A rounding change of that size moves the mean KL against the reference by up to 0.008. The suite flags a KL more than 2% above the baseline, about 0.0013 on the short texts. KL does not cover scheduling, prefix reuse, snapshots, sampling or long-context retrieval, so the quick tier adds the lifecycle checks and a replay, and the full tier adds quality and long context.

## Isolation

Changing the step width moved the logprob margin between a position's two best tokens by up to 2.4 nats, with a p99 of 1.1. Of 122 argmax changes between widths 1, 4 and 8, every new token was among the top 5 and at most 1.5 nats below the best. Only 32 of 40 changes from width 1 picked the runner-up.

The isolation check now runs each request alone with its top-5 logprobs as the reference. A batched request passes if it agrees up to its first difference and its token there is in the reference's top 5 and less than 2 nats below the best.

Every run on both builds passed. All divergences picked tokens 0.09 to 0.46 nats below the best. The colors prompt diverged after 15 tokens, the Python prompt after 14 and the Apollo prompt after 2, as in the failures of round 11. The observed differences fit the measured rounding variation. The check stops at the first difference. It cannot detect an error within that tolerance or check later tokens.

## Candidate against main

| Metric                             |       `main` |                 Candidate |
| ---------------------------------- | -----------: | ------------------------: |
| KL short, width 4                  |      0.06482 | 0.06482, identical logits |
| Pi fix-bug, overall tok/s          |         82.5 |                      83.8 |
| Pi explain, overall tok/s          |         85.0 |                      85.2 |
| Pi fix-bug, decode tok/s           |        109.0 |                     108.6 |
| Retrieval 32K / 112K, facts of 144 |    143 / 143 |                 143 / 143 |
| Retrieval 32K / 112K, chains of 18 |      16 / 17 |                   16 / 17 |
| MATH level 5, of 24 per seed       |   23, 23, 23 |                23, 23, 22 |
| Coding, tools                      |    9/10, 6/6 |                 9/10, 6/6 |
| 161K retrieval, seed 0             | not measured |                48/48, 6/6 |
| Gemma 4 decode, batch 1 and 4, ms  |  9.71, 15.26 |               9.71, 15.46 |

The `main` quality numbers come from [round 11](2026-12-12-qwen4-round-11.md), its overall replay speeds from the shared-serving record as medians of three, and its decode speed from one quick run today. The candidate's replays are medians of three in the full tier. The replays differ by less than run noise, and MATH samples at temperature 1, so one problem is within its noise. A 32K prompt next to a decoding stream took 25.0 s to its first token and slowed the stream from 45.1 to 2.3 steps/s; this prompt now comes from the novels instead of tt-metal sources, so the numbers do not compare exactly with round 11. No engine error or stall occurred in the full run, so the SIGBUS exits of the shared-serving record did not recur. Their cause remains unknown.

## Simplification

Tracked code outside `docs/` went from 27,212 lines on `main` to 26,362, 3.1% fewer, including tests, scripts and kernels. The deletions were one-experiment scripts whose records keep their results (`acc_summary.py`, `bfp_grid.py`, `precision_study.py`, `gpqa_eval.py`, `qwen4_lanes.py`, `soak.py`, `stress.py`, `memory_report.py`, `bench_tis.py`, `ttft_lengths.py`; they last existed at `7c664e1`), `regress.py`, the reasoning and needle sets of `capability.py`, duplicated test fixtures, one unused header and four dead functions. The suite added about 420 lines.

The 50% target was not reachable without removing features. Kernels are 35% of the code, and each one replaced a ttnn op that left DRAM bandwidth unused. The two models share their weight streams, routing, experts, sampling and checkpoint code since the shared runtime. The rest differs in substance, Gemma 4's sliding attention and stateless KV against Qwen4's Gated DeltaNet, sparse attention, hyper-connections, MTP and lane state. A dead-code scan found only the four functions removed here. Performance work stopped too. The 10% target had no evidence-backed path, because earlier rounds found the decode experts at the DRAM limit and prefill passes bound by device time.

## Decision

`scripts/suite.py` replaces `regress.py` and the per-round shell scripts. It refuses to start while another process holds the device or the port, stops the server with SIGTERM to `vllm serve`, and writes `results.json` with the commit, each step's time and the metrics. The candidate merges into `main`.

Raw tt-scope captures took 126 GB of the root disk, which was 93% full; they and five weight caches of retired checkpoint variants (90 GB) were deleted. The records keep the conclusions.

## Checks after the merge

After the merge, `8341c12` installs vLLM from a prebuilt wheel of the same revision, `d865a2`, so a lock change no longer builds vLLM with cargo. The quick tier repeated Qwen4 device logits exactly (134 s). Gemma 4 repeated every KL row and decoded token (131 s). Replay and decode speeds stayed within 1% ([wheel-quick.json](2026-12-13-validation-suite/wheel-quick.json), [wheel-gemma-quick.json](2026-12-13-validation-suite/wheel-gemma-quick.json)). The two rejected scheduler changes of the shared-serving record and the traced prefill of round 8 are now the tags `archive/qwen4-shared-serving` and `archive/qwen4-prefill-trace`.

vllm-tenstorrent dd348d then dropped a model hook, a config class and a mesh field that nothing used, and tt-models opens its test mesh through the backend's `open_mesh`. Before the pin, the quick tiers ran against that checkout through `PYTHONPATH`: both repeated the logits, and the 46 device tests passed ([trim-quick.json](2026-12-13-validation-suite/trim-quick.json), [trim-gemma-quick.json](2026-12-13-validation-suite/trim-gemma-quick.json)). The full tier on the pinned build, a6b696, took 1584 s and repeated every KL, top-1 and quality score of the candidate's full run. Its replays ran within 0.4% ([close-full.json](2026-12-13-validation-suite/close-full.json)). The two adapters share almost no code, because Gemma 4 keeps no per-request state and Qwen4 keeps lanes and snapshots, so the backend and the adapters stay as they are.

Still open are the SIGBUS exits, prefill passes stalling other lanes' decode, and long-context recall at 190K and 256K ([round 11](2026-12-12-qwen4-round-11.md)).

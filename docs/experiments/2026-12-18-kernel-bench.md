# A benchmark of kernel development tasks

2026-12-18, one N300d, branch `feat/kernel-bench`. The [kernel lab record](2026-12-18-kernel-lab.md) ended with tasks that every agent passed at the first run, so they measured nothing about tools. We built a [benchmark](../kernel-bench.md) of eight tasks with hidden graders and performance contracts, calibrated it with blinded agents, and compared agents with and without `tt-warm` and `tt-tape`.

The graders work: every reference passed, every planted fault failed and repeated timings stayed within 1.5%. The tasks do not yet separate tool sets. A blinded GPT 6.3 Astra agent at medium effort solved all seven calibration tasks without `tt-warm` or `tt-tape`. Each reached the contract in 1.5 to 6 minutes, and three of the four calibrated tasks with a reference beat that reference. One pair per task has run. The tools arm ended faster in all three: 26% on `add_norm`, and about 2% on `exchange_stream` and `gemma_decode`, which is within the noise of the first and just beyond that of the second. Two base runs of `add_norm` differ by 10%, so one pair cannot settle these. The five-pair extension stopped at its first run because the agent provider ran out of credits a third time. A shared `tt-warm` history also leaked one run's notes into the next, which invalidated that run and is now fixed.

## Where the tasks come from

The [agent loop](https://github.com/Stanley5249/tt-models/blob/feat/agent-loop/docs/experiments/2026-12-18-agent-loop.md) and [kernel lab](2026-12-18-kernel-lab.md) records counted where 20 sessions on Gemma 4, Qwen4, Inkling 2 Mini and the profiler spent their time, and which difficulties cost real time in new kernels: silent wrong values (8 sessions), layout and L1 limits (7), a speedup that did not carry over to the model (7), hangs (6) and two-chip constraints (4). We looked for commits that solved such a problem in one reviewable change and still revert cleanly on the current tree.

| Task | Source | Original decision and bottleneck | Why it is in |
| --- | --- | --- | --- |
| `exchange_stream` | [`9f52319`][exchange], Inkling decode | The gateway gathered all partials before sending the first packet; streaming them cut the 8-row exchange from 28 to 12 us | Two-chip data movement inside a fused program, the hardest kind in the history |
| `pair_reduce_bfp8` | [`1e4d344`][bfp8], Inkling and Qwen4 prefill | Four BFP8 tiles fit a fabric packet that holds two BF16 tiles | A data-format change that touches four kernels and the host; quality must hold |
| `convolve_prefill` | [`947bb78`][conv], Inkling prefill | A RISC-V core copied rows through L1, ten times slower than the NoC | Data movement in a stateful op with snapshots and resume |
| `gemma_decode` | [`52e1968`][depth], Gemma 4 decode | Four down reads in flight competed with gate and up reads for DRAM banks; step noise hid it | Diagnosis in a full model, where the cause is far from the symptom |
| `chip_sum_fix` | First pilot | Planted hang and wrong offset in the all-reduce | Debugging control; the pilot showed that agents find planted faults by reading |
| `row_softmax` | First pilot | No softmax op to adapt | Easy construction control |
| `add_norm` | Every model's sublayer | The pilot's fused op had no speed target and was solved by copying `rms_norm` | Fusion that must also beat the two ops it replaces |
| `wide_softmax` | Sampling heads of Gemma 4 and Inkling | Inkling's head was paced by work on few cores | A new multi-core program with no solution anywhere, 3 times faster than the library op |

The tasks cover new kernels (3), algorithmic or format changes (2), fusion (1), data movement and layout (3), multi-core work (2), two-chip communication (3), stateful computation (1), debugging (1), diagnosis in a full model (1) and performance optimization (6). A task can count in several categories. These counts describe the benchmark, not how often each problem occurs.

## Challenging the task list

We tried to argue each task out before freezing it.

- **Reverted optimizations have an answer.** The workspace has no history and no experiment records, and the briefs state the goal, not the change. Neighboring code can still show the pattern: other gateways stream, and `pair_reduce` has a format table. A real developer has the same neighbors, so we kept them and counted the tasks as "solution exists" in the report. Three tasks have no solution anywhere.
- **Planted faults are known to be easy.** `chip_sum_fix` stays as a control and its result is expected to be a ceiling.
- **Some tasks are a parameter away.** `gemma_decode` is fixed by one number, but finding which of hundreds needs a measurement that the step's noise hides. We kept it because that diagnosis cost real time in the history, and we report it separately from kernel construction.
- **Op-level timing can mislead.** The Inkling projection record showed a replay that won and a model that lost. Only `gemma_decode` times a whole model; the other contracts are op times. The limits below say what this misses.
- **Missing problems.** We found no clean, small task for speculative rollback of recurrent state (Qwen4), sparse key selection in long prefill, host-side gaps, or observer effects of profiling. These remain coverage gaps.
- **Tool bias.** We chose tasks and contracts from the history and froze them before any tool comparison. No task needs a hang to happen or a tool to be used.

## How we validated the graders

For every task with a reference, `kbench check` graded the starter and the reference three times and each planted fault once, all in fresh processes:

| Task | Starter | Reference | Spread of repeats | Planted fault | Contract |
| --- | --: | --: | --: | --- | --: |
| `convolve_prefill`, us per 512-row pass | 1386 | 110 | 0.2%, 0.9% | ignores the per-head change: rejected | 430 |
| `exchange_stream`, us at 8 rows | 89.5 | 77.9 | 0.7%, 0.6% | wrong peer: rejected | 81 |
| `pair_reduce_bfp8`, us for BFP8 1024 x 2048 | fails, BF16 831 | 423 | 0.4% | BF16 tile size: rejected | 525 |
| `gemma_decode`, ms per step at batch 8 | 19.55 | 18.95 | 1.2%, 0.8% | LoFi linears: tokens differ, rejected | 19.1 |
| `chip_sum_fix`, us for 1024 x 2048 | hangs | 830 | 0.1% | offsets still rotated: rejected | correct, at most 856 |

Each contract closes three quarters of the gap between starter and reference, so a developer must find most of the known gain. `row_softmax`, `add_norm` and `wide_softmax` have no reference. Their contracts come from the library: `ttnn.add` and `rms_norm` take 37.5 us at width 2880, and `ttnn.multiply` and `ttnn.softmax` take 1830 us at width 65536. We set 30 us and 600 us before any agent ran.

The convolution checks also found a bug in our first grader: it placed a pass at a row its prefill parts did not allow. The exchange grader first packed rows of short tiles in the wrong face order. Both were grader faults that `check` exposed because the reference failed.

The first `gemma_decode` grader used the prompt seed that the public script also uses. Calibration run c05 tuned on that seed, so we moved the grader to seeds 7 and 11, regraded c05 and raised the contract from 19.0 to 19.1 ms to match the reference on the new seeds. The table shows the hidden seeds. Before the comparison reached `gemma_decode`, we moved the task to the BF16 checkpoint `google/gemma-4-26B-A4B-it` so that the QAT weights could be deleted. On BF16 the starter took 18.36 to 18.62 ms over three fresh grades (mean 18.49) and the reference 17.90 to 17.91 ms. The old 19.1 ms contract would pass the unchanged starter, so the same rule gives a new contract of 18.05 ms with a noise of 1.5%. Calibration run c05 used the QAT checkpoint and its old contract.

## Protocol

We fixed the comparison before any tools-arm run, on 2026-12-18 at 14:10 local time. The choice follows category coverage, not expected tool wins:

- `add_norm`: a new single-chip kernel with no reference fix.
- `exchange_stream`: multi-chip communication.
- `gemma_decode`: a full-model change where each check takes about 30 s.

Each task gets one base run and one tools run under the deadline protocol. The arm order alternates by task: base first for `add_norm` and `gemma_decode`, tools first for `exchange_stream`. Each run gets a fresh agent and a fresh workspace, and only one agent uses the card at a time. The primary outcome is the best graded metric committed before the deadline. Secondary outcomes are time to the first correct commit, time to the first verified gain, commands and failed commands.

One pair per task cannot separate a tool effect from run-to-run variation. We report these runs as descriptive evidence, not as a test.

We fixed an extension on 2026-12-18 at 14:45, before running it: four more pairs per task, for five in all, to estimate the spread between runs. The extension runs are named `x` and kept apart from the first pairs. Within each task the order flips with every pair, continuing from the first pair. Pairs run task by task in the order `add_norm`, `exchange_stream`, `gemma_decode`. A run that stops for a reason outside the task, such as the provider's credits, is kept in its record and its arm runs again from scratch.

## Calibration

Each run gave a fresh GPT 6.3 Astra agent, at medium effort and priority tier, the base arm and the one-paragraph prompt from the [guide](../kernel-bench.md#run-an-attempt). We checked the executed model and options of every run in T3 and audited each transcript for reads outside the workspace. The first five runs used the contract protocol, which stops at the contract. We then switched to the deadline protocol because stopping early hides any effect a tool could have on later iterations.

| Run | Task | Protocol | First correct | Best | Contract | Commits | Commands, failed |
| --- | --- | --- | --: | --: | --: | --: | --: |
| c01 | `row_softmax` | contract | 92 s | 304 us at 4096 | correct | 1 | 12, 3 |
| c02 | `pair_reduce_bfp8` | contract | 152 s | 449 us | 525 | 1 | 21, 3 |
| c03 | `convolve_prefill` | contract | 103 s | 89 us | 430 | 1 | 10, 2 |
| c04 | `exchange_stream` | contract | 167 s | 73.9 us | 81 | 1 | 23, 4 |
| c05 | `gemma_decode` | contract | 364 s | 17.9 ms | 19.1 | 1 | 32, 2 |
| c06 | `add_norm` | deadline | 81 s | 12.9 us | 30 | 15 | 162, 7 |
| c07 | `wide_softmax` | deadline | 126 s | 92.7 us | 600 | 13 | 86, 6 |

Every commit graded correct. Agents beat the historical reference on `convolve_prefill` and `exchange_stream`, and `gemma_decode` found a different fix: separate down-projection workers at batch 8 instead of fewer reads in flight. Under the deadline protocol, `add_norm` went from 28.7 us to 12.9 us in 15 commits, and `wide_softmax` from 140 us to 92.7 us. These curves give a tool room to change the outcome. A met contract does not.

During c05 we deleted the shared runtime environment by mistake and rebuilt it within about a minute. One of the agent's commands failed in that window. Its run record notes the incident.

## Comparison

Runs are named in the order they started. Each row is one fresh agent with a 15-minute deadline.

| Run | Task | Arm | Status | First correct | Best | Final | Commits | Commands, failed | Tool commands |
| --- | --- | --- | --- | --: | --: | --: | --: | --: | --: |
| p01 | `add_norm` | base | valid | 90 s | 11.65 us | 12.03 us | 13 | 107, 1 | 0 |
| p02 | `add_norm` | tools | stopped at 9.6 min: credits | 68 s | 13.95 us | 14.80 us | 7 | 67, 6 | 36 |
| p03 | `add_norm` | tools | invalid: saw p02's notes | 77 s | 9.38 us | 9.38 us | 13 | 175, 4 | 65 |
| p04 | `add_norm` | tools | valid, reruns p02 | 111 s | 8.57 us | 8.57 us | 15 | 120, 3 | 70 |
| p05 | `exchange_stream` | tools | valid | 52 s | 68.2 us | 68.4 us | 14 | 117, 3 | 0 |
| p06 | `exchange_stream` | base | no work: credits |  |  |  | 0 | 0 |  |
| p07 | `exchange_stream` | base | valid, reruns p06 | 70 s | 69.3 us | 70.0 us | 11 | 102, 7 | 0 |
| p08 | `gemma_decode` | base | valid | 255 s | 17.11 ms | 17.11 ms | 5 | 85, 8 | 0 |
| p09 | `gemma_decode` | tools | valid | 207 s | 16.83 ms | 16.89 ms | 5 | 104, 14 | 54 |
| x01 | `add_norm` | tools | stopped at 8.6 min: credits | 83 s | 11.47 us | 11.96 us | 12 | 67, 4 | 45 |
| x01r | `add_norm` | tools | valid, reruns x01 | 118 s | 9.43 us | 9.43 us | 17 | 119, 3 | 73 |
| x02 | `add_norm` | base | valid | 66 s | 12.12 us | 12.12 us | 9 | 104, 13 | 0 |
| x03 | `add_norm` | base | valid | 77 s | 13.54 us | 13.54 us | 12 | 141, 5 | 0 |
| x04 | `add_norm` | tools | valid | 60 s | 11.55 us | 11.63 us | 13 | 115, 8 | 66 |
| x05 | `add_norm` | tools | stopped at 12.3 min: credits | 65 s | 9.52 us | 9.52 us | 13 | 97, 5 | 57 |

Tool commands count the agent's own `tt-warm` and `tt-tape` commands, not the `tt-warm stop` that `finish` sends. No run used `tt-tape`. `scripts/bench/kbench/summary.py` builds the tables below from the valid runs. Medians come with the range in brackets once a cell has more than one run.

| Task | Arm | Runs | Success | Best | Final | First correct s | First gain s | Commands | Failed | Tool commands | Runs using tools | Device test s |
| --- | --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `add_norm` | base | 3 | 3/3 | 12.12 [11.65-13.54] | 12.12 [12.03-13.54] | 76.5 [65.6-90.2] | 76.5 [65.6-90.2] | 107 [104-141] | 5 [1-13] | 0 [0-0] | 0/3 | 4.349 [4.136-4.445] |
| `add_norm` | tools | 3 | 3/3 | 9.431 [8.569-11.55] | 9.431 [8.569-11.63] | 110.6 [60.1-117.5] | 110.6 [60.1-117.5] | 119 [115-120] | 3 [3-8] | 70 [66-73] | 3/3 | 4.564 [1.971-4.576] |
| `exchange_stream` | base | 1 | 1/1 | 69.33 | 69.97 | 70.2 | 119.2 | 102 | 7 | 0 | 0/1 | 4.483 |
| `exchange_stream` | tools | 1 | 1/1 | 68.22 | 68.37 | 52.3 | 52.3 | 117 | 3 | 0 | 0/1 | - |
| `gemma_decode` | base | 1 | 1/1 | 17.11 | 17.11 | 255.2 | 255.2 | 85 | 8 | 0 | 0/1 | 49.59 |
| `gemma_decode` | tools | 1 | 1/1 | 16.83 | 16.89 | 206.7 | 312.7 | 104 | 14 | 54 | 1/1 | - |

| Task | Pairs | Tools best / base best, per pair | Median ratio | Tools faster beyond noise | Base faster beyond noise |
| --- | --: | --- | --: | --: | --: |
| `add_norm` | 3 | 0.736, 0.778, 0.853 | 0.778 | 3/3 | 0/3 |
| `exchange_stream` | 1 | 0.984 | 0.984 | 0/1 | 0/1 |
| `gemma_decode` | 1 | 0.983 | 0.983 | 1/1 | 0/1 |

Every graded commit in every run was correct, and all ten valid runs met their contracts. The tools arm was faster in all five pairs, beyond the task's noise in four of them. `add_norm` now has three pairs, with ratios from 0.74 to 0.85. Base runs of that task range from 11.65 to 13.54 us, about 16%, and tools runs from 8.57 to 11.55 us, so the gap is larger than the spread within either arm, but three pairs are still few. `exchange_stream` and `gemma_decode` have one pair each and show gains under 2%. The tools were available in every tools run but not always used. p05 never ran them, and p09 spent 38 of its 54 tool commands on `tt-warm status`.

Four runs are kept only as records. p02, x01 and x05 lost their last minutes when the agent provider ran out of credits; p02's uncommitted edits are in its run record and were not graded, and x01 and x05 had none. x01r reran x01's arm from scratch in a new workspace. p03 is invalid because `tt-warm` kept its history in the home directory, shared by every run. p03's first command, `tt-warm history add_norm`, listed 11 notes and timings from p02, and the agent said so in its reply. We moved the tools' state into each workspace (`bef3c21`) and reran the arm as p04. Earlier tools runs could not see each other's notes, because p02 was the first tools run of `add_norm` and found none. p06 did no work before the credits ran out and was rerun as p07.

The extension resumed with x01r and completed `add_norm` pairs 2 and 3. It stopped again at x05, the first run of pair 4, when the credits ran out a fourth time.

## Direct tool measurements

These do not depend on an agent. In a tools workspace, `tt-warm run` of a device test took 8.5 s on a cold worker and 0.6 s warm. In the agent runs the median device test took 4.1 to 4.5 s without the tools. With a warm worker it took 1.4 s in p02 but 4.6 s in p04, whose tests compiled new kernels each time, so the saving depends on what the command rebuilds. A 15-minute run holds about 100 device commands, so the saving is a few minutes of waiting at most, less than the agents' thinking time. The [kernel lab record](2026-12-18-kernel-lab.md) has the hang-report measurements of `tt-tape`.

## What we did not measure

- **`tt-scope`**: the profiler is not part of this project's environment, so no arm includes it.
- **Engineering cost**: the host did not report tokens. We counted transcript items instead, which are not comparable across agents.
- **Variation**: one agent model, one effort level and one card. `add_norm` has three pairs and the other tasks one. A claim about tools needs at least five pairs per task.
- **Op time against model time**: six contracts time one op in a trace. Only `gemma_decode` checks that a gain reaches the model.
- **Blinding**: tool state was shared between runs until `bef3c21`, which invalidated p03. The agent could also read outside its workspace. The prompt forbids it and our audits found no case, but the file system does not enforce it. Some base-arm docstrings in `scripts/bench` still name `tt-warm`.
- **Coverage**: speculative rollback, sparse selection in long prefill, host gaps and observer effects have no task.

## Next steps

When the agent provider has credits, rerun x05's arm as a fresh run (x05r) and continue from x06 in the order fixed above. Then rerun `summary.py`. If the agents keep matching or beating the references, add tasks without a known answer, such as the coverage gaps above, before adding more pairs.

[exchange]: https://github.com/Stanley5249/tt-models/commit/9f52319b0d7b6c8adb784a1037e9fdb5925ccf25
[bfp8]: https://github.com/Stanley5249/tt-models/commit/1e4d3448d707eb0fc0e1d95f7c8eace875291c59
[conv]: https://github.com/Stanley5249/tt-models/commit/947bb78ef1ecf5c4819035310fd005aab25db827
[depth]: https://github.com/Stanley5249/tt-models/commit/52e1968aa1464cc10a28d9f494cd44fe7acaee95

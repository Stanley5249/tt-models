# A benchmark of kernel development tasks

2026-12-18, one N300d, branch `feat/kernel-bench`. The [kernel lab record](2026-12-18-kernel-lab.md) ended with tasks that every agent passed at the first run, so they measured nothing about tools. We built a [benchmark](../kernel-bench.md) of eight tasks with hidden graders and performance contracts, calibrated it with blinded agents, and compared agents with and without `tt-warm` and `tt-tape`.

RESULTS_SUMMARY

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
| `gemma_decode`, ms per step at batch 8 | 19.50 | 18.79 | 1.1%, 0.0% | LoFi linears: tokens differ, rejected | 19.0 |
| `chip_sum_fix`, us for 1024 x 2048 | hangs | 830 | 0.1% | offsets still rotated: rejected | correct, at most 856 |

Each contract closes three quarters of the gap between starter and reference, so a developer must find most of the known gain. `row_softmax`, `add_norm` and `wide_softmax` have no reference. Their contracts come from the library: `ttnn.add` and `rms_norm` take 37.5 us at width 2880, and `ttnn.multiply` and `ttnn.softmax` take 1830 us at width 65536. We set 30 us and 600 us before any agent ran.

The convolution checks also found a bug in our first grader: it placed a pass at a row its prefill parts did not allow. The exchange grader first packed rows of short tiles in the wrong face order. Both were grader faults that `check` exposed because the reference failed.

## Protocol

We fixed the comparison before any tools-arm run, on 2026-12-18 at 14:10 local time. The choice follows category coverage, not expected tool wins:

- `add_norm`: a new single-chip kernel with no reference fix.
- `exchange_stream`: multi-chip communication.
- `gemma_decode`: a full-model change where each check takes about 30 s.

Each task gets one base run and one tools run under the deadline protocol. The arm order alternates by task: base first for `add_norm` and `gemma_decode`, tools first for `exchange_stream`. Each run gets a fresh agent and a fresh workspace, and only one agent uses the card at a time. The primary outcome is the best graded metric committed before the deadline. Secondary outcomes are time to the first correct commit, time to the first verified gain, commands and failed commands.

One pair per task cannot separate a tool effect from run-to-run variation. We report these runs as descriptive evidence, not as a test.

CALIBRATION_AND_COMPARISON

[exchange]: https://github.com/Stanley5249/tt-models/commit/9f52319b0d7b6c8adb784a1037e9fdb5925ccf25
[bfp8]: https://github.com/Stanley5249/tt-models/commit/1e4d3448d707eb0fc0e1d95f7c8eace875291c59
[conv]: https://github.com/Stanley5249/tt-models/commit/947bb78ef1ecf5c4819035310fd005aab25db827
[depth]: https://github.com/Stanley5249/tt-models/commit/52e1968aa1464cc10a28d9f494cd44fe7acaee95

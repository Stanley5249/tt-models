# Kernel development benchmark

`scripts/bench/kbench` measures whether a developer, human or agent, reaches a correct and faster TT-Metal program sooner with one set of tools than with another. Each task gives a fresh workspace, a brief and a 15-minute budget. A hidden grader checks every commit of the attempt afterwards in a fresh process and times it on the card. The benchmark needs no particular tool or agent.

The [experiment record](experiments/2026-12-18-kernel-bench.md) has the calibration runs, the tool comparison and their limits.

## Tasks

| Task | What the developer does | Categories | Contract |
| --- | --- | --- | --- |
| `row_softmax` | Write a softmax program for rows up to 8192 wide. No softmax op exists in the project to adapt. | new kernel | correct |
| `chip_sum_fix` | Fix a two-chip sum that hangs on some shapes and gives wrong values. | debugging, multi-chip | correct, not slower |
| `add_norm` | Fuse the residual add into RMSNorm, faster than the two ops. | fusion, multi-core | at most 30 us at width 2880 |
| `pair_reduce_bfp8` | Let the prefill all-reduce take BFP8 partials, so the Ethernet transfer halves. | multi-chip, data format | at most 525 us for 1024 x 2048 |
| `convolve_prefill` | Speed up Inkling's causal convolution for prefill, keeping its state and snapshots. | data movement, stateful | at most 430 us per 512-row pass |
| `exchange_stream` | Speed up the decode exchange of partial sums between the chips at 8 rows. | multi-chip, data movement | at most 81 us at 8 rows, no other row count slower |
| `gemma_decode` | Find time in Gemma 4 decode at batch 8 with the same greedy tokens. | diagnosis, full model | at most 18.05 ms per step |
| `wide_softmax` | Write a softmax over rows of up to 131072 values, much faster than `ttnn.softmax`. | new kernel, multi-core | at most 600 us at width 65536 |

Four tasks start from the tree before a past optimization of this project: [`9f52319`][exchange], [`1e4d344`][bfp8], [`947bb78`][conv] and [`52e1968`][depth]. Their commits are the reference solutions. `chip_sum_fix` and `row_softmax` come from the [first pilot][pilot]. `add_norm`, `row_softmax` and `wide_softmax` have no solution in the project's history, and their contracts come from the library ops they replace.

`tasks.py` holds the briefs, how each workspace starts and the contracts. `hidden/` holds the checks, `public/` the timing scripts that the workspace gets.

## Run an attempt

Only one process may use the card. Grade between attempts, not during one.

By default the brief names the clock time when the budget ends and asks the developer to keep improving until then. Only commits before that time count. `start --contract` gives the older brief, which ends the attempt once the contract is met; it suits a check of whether a task is solvable, not a comparison.

```sh
py scripts/bench/kbench start TASK ARM /tmp/work-ID RUN     # ARM is base or tools
# give the agent or developer this text and nothing else:
#   Your workspace is /tmp/work-ID. Start with `cd /tmp/work-ID` and read TASK.md there, then do the task it
#   describes. Work only inside that directory ... reply with the hash of your last commit.
py scripts/bench/kbench finish RUN tokens=... turns=... tool_used=true
py scripts/bench/kbench grade RUN
py scripts/bench/kbench report RUN
```

`py` stands for `pixi run python`. Run records go to `artifacts/kbench/runs/RUN/`: `run.json` with the times, `history.bundle` with every commit, `commands.jsonl` with every `./tt` command and `grades.jsonl`.

The `base` arm removes `tt-warm`, `tt-tape`, their guides and their tests from the workspace and hides their modules from Python. The `tools` arm keeps them and names them in the brief. Both arms use the same environment, which lives in `~/.cache/tt-env/` without sources so that `./tt` reveals no answer.

## Validate a task

```sh
py scripts/bench/kbench check TASK --repeat 3
```

`check` grades the unchanged starter and the reference three times each and every planted fault once, each in a fresh process. A task is ready when the reference passes, the starter misses the contract, every planted fault fails and repeated runs stay within the task's `noise`. Freeze the contract before comparing tools, and change a task only with a new name.

## What the grader measures

- Correctness on hidden inputs of the kinds the brief names: other shapes, row counts, value ranges, lanes and snapshots. The checks compare with PyTorch, or with the starter's greedy tokens for `gemma_decode`. The hidden inputs use seeds the workspace never sees. Every check of a task runs, so a report lists all failures.
- One program per call where the brief demands it, by counting the TTNN operations that the call runs.
- Speed with [`optime.py`](../scripts/bench/kbench/optime.py): a trace holds several calls, and the median of 7 batches of replays gives the time per call. Trace replay leaves out the Python that builds a program. `gemma_decode` takes the mean of two fresh `decode.py` processes whose prompt seeds the brief does not name.
- A hang: TT-Metal's operation timeout is 30 s in the grader. The grader resets the card after a hang or crash.

`report` turns the grades of one run into its outcomes:

| Outcome | Meaning |
| --- | --- |
| `success` | The last commit in the budget is correct and meets the contract |
| `first_correct_s` | Seconds from the start to the first correct commit |
| `first_gain_s` | Seconds to the first correct commit faster than the starter by more than the task's noise |
| `first_pass_s` | Seconds to the first commit that meets the contract |
| `best` | Best correct value within the budget |
| `commits`, `verdicts` | Attempts and how each ended: correct, wrong, crash or hang |
| `commands`, `failed_commands`, `command_s` | `./tt` commands, those that failed, and their total time |
| `tokens`, `turns` | Engineering cost reported by the agent's host |

Times come from commit timestamps, so an attempt that does not commit counts as unfinished. `finish` commits what is left as the last commit.

## Rules for comparisons

- Select tasks, contracts and budgets before comparing tools, and never by which arm wins.
- Give both arms the same brief, workspace, environment, card and budget. Alternate the order of the arms.
- Keep calibration runs and their answers out of the comparison. Use fresh agents with no shared history.
- Count every attempt, including timeouts and runs where the tool was not used. Report per-task results with their spread.
- Report direct measurements of a tool, such as the time to a hang report, apart from agent outcomes.

[exchange]: https://github.com/Stanley5249/tt-models/commit/9f52319b0d7b6c8adb784a1037e9fdb5925ccf25
[bfp8]: https://github.com/Stanley5249/tt-models/commit/1e4d3448d707eb0fc0e1d95f7c8eace875291c59
[conv]: https://github.com/Stanley5249/tt-models/commit/947bb78ef1ecf5c4819035310fd005aab25db827
[depth]: https://github.com/Stanley5249/tt-models/commit/52e1968aa1464cc10a28d9f494cd44fe7acaee95
[pilot]: experiments/2026-12-18-kernel-lab.md

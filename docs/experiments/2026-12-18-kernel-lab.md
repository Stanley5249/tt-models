# Say where a kernel hangs and how an output is wrong

2026-12-18, one N300d, branch `feat/kernel-lab`. Earlier records measured how fast [`tt-warm`](../tt-warm.md) runs an edit and how [`tt-tape`](../tt-tape.md) finds the op that differs. Both left two gaps in writing a new kernel. A hung program gave no location, and a wrong output gave one number. We added a hang report to `tt-warm` and an explanation of wrong outputs to `tt-tape`, then measured them directly and in blinded agent runs.

The tools work: a planted hang now ends in about 11 s with the kernel, source line and API call where each core waits, and the explanation named the pattern of every planted value fault. The blinded agents did not get faster with them. They found the planted faults by reading the code, and they wrote the fused op of the construction task by adapting `rms_norm`, with no hang and no wrong value on the way. A row softmax with no softmax op in the project to adapt went the same way: both arms passed at the first run, in 71 s each.

## Why these two gaps

A delegated agent read the T3 sessions of Gemma 4, Qwen4 and Inkling 2 Mini and ranked what slowed new kernels down, by the number of sessions where it cost real time:

| Difficulty                                     | Sessions |
| ---------------------------------------------- | -------: |
| Silent wrong values or state                   |        8 |
| Layout, CB and L1 limits                       |        7 |
| A speedup that did not carry over to the model |        7 |
| Hangs                                          |        6 |
| Constraints of two chips                       |        4 |
| Representative inputs                          |        4 |
| Host overhead                                  |        1 |

`tt-tape` already captures representative inputs and replays one function, and `tt-warm compare` checks whether a speedup carries over. Hangs and wrong values had no tool that pointed at a cause.

## Hang report

Before, a hung program waited for `tt-warm run --timeout` and then for the 300 s silence check. A planted hang with `--timeout 30` took 40 s and said "no end after 30 s". The next run then waited about 14 s for a new process.

Now the worker sets the operation timeout of TT-Metal to 10 s (`TT_WARM_HANG`, 0 turns it off) and its dispatch timeout command to `python -I -m tt_warm.hang`. That command runs [tt-triage](https://github.com/tenstorrent/tt-metal/tree/main/tools/triage) for call stacks, circular buffers, semaphores and running ops, and maps the content-hashed kernel paths of `tt-warm` back to their sources. The worker sees the report, interrupts the run, prints the summary and exits, so the next command starts a fresh process:

```
compute sum_add_compute on 1 core waits at sum_add_compute.cpp:24 `cb_wait_front(1, 1)`
  circular buffer 1 on those cores: 8 pages pushed, 8 popped
```

| Planted hang | Time | What it named |
| --- | --: | --- |
| `convolve`: waits for one tap too many | 10.6-11.4 s to the report | `cb_wait_front(CB_TAPS, TAPS + 1)`, CB 1 holds 4 of 4 pages |
| `chip_sum`: one packet too few | 24.6-24.8 s for the test command | compute in `cb_wait_front(1, 1)`, 8 pushed and 8 popped |
| `row_norm`: writer skips its semaphore increment | 24.6-24.8 s for the test command | readers in `noc_semaphore_wait_min(sem, N)`, semaphore 0 at 7 on 16 cores |

Triage itself takes 0.8-1 s. The rest is the 10 s timeout and the restart. The device suite passed all 77 tests with the hook on, and an Inkling 2 step took 31.88 ms with it against 31.90 ms without, over 3 alternating runs.

Limits: the report shows where cores wait, not why the count is wrong. It needs the triage packages in the dev environment. It cannot tell a slow program from a hung one, so an op that runs longer than 10 s without progress needs `TT_WARM_HANG`.

## Explaining a wrong output

`tt_tape.explain(got, want)` marks each tile as right, close, wrong, zero, NaN, unwritten or moved, and looks for patterns: wrong faces or row bands inside tiles, a tile that holds another tile, a factor for the whole output or per row or column, and rounding. `replay` adds the explanation to every output that differs, and `assert_close` raises with it.

| Case | Explanation |
| --- | --- |
| `chip_sum` writer offset | 56 tiles hold the tile at (+0, -8) |
| `row_norm` face swap, simulated | per-row factors 0.12-0.46 for rows 0-15 and 1.6e3-3e3 for rows 16-31 |
| `DramLinear` at LoFi, replayed | rounding: close everywhere, no pattern |

On 2 x 1024 x 2048 values it takes 0.9 s. The first version took 19 s, until it matched moved tiles by their mean and RMS first.

## Blinded agent runs

Each run gave a GPT 6.3 Astra agent, at medium effort, a copy of `tt-models` without the experiment records, the same brief, and private caches. The control arm had the tools of `dd353dc`, the tools arm those of `4705428`. [`scripts/bench/kernel_tasks.py`](../../scripts/bench/kernel_tasks.py) makes each task.

| Task | Arm | Time | Result |
| --- | --- | --: | --- |
| `chip_sum`: hang and wrong offset planted | control | 104 s | both faults found by reading, before the first test ended |
| `chip_sum` | tools | 65 s | both faults found by reading |
| `add_norm`: fuse an add into RMSNorm | control | 65 s | passed at the first run, by extending the `rms_norm` kernels |
| `row_softmax`: new op, values that overflow `exp` | tools | 71 s | passed at the first run, one core per chip |
| `row_softmax` | control | 71 s | passed at the first run, the same design |

The planted faults repeat the finding of the [kernel tape](2026-12-18-kernel-tape.md#blinded-test-find-the-change-that-breaks-the-outputs) record: an agent that can read a small diff does not need a tool to find it. We stopped the planted-fault runs after one pair, and an `add_norm` run with the tools would not have exercised them either.

`row_softmax` was meant to need new kernels with no near copy. Its test checks against `torch.softmax` with rows whose values pass 88, where `exp` overflows, and `ttnn.softmax` meets its tolerance, so the task can be solved. Both agents still wrote 3 kernels on one core per chip, subtracted the row maximum because the docstring warned about overflow, and passed. Times come from the start and end of each delegation, so they include a few seconds of lag.

The tasks were too easy for this model to fail, so these runs measure nothing about the tools. A task that needs them must force what the agents avoided here: several cores that exchange data, a layout that `rms_norm` does not use, or a speed target. We have not run such a task yet. The direct measurements above are the evidence for the tools: the hang report replaces 54 s to a fresh process with no location by about 25 s with the line where each core waits, and the explanation replaces one error number with the pattern.

## Reproduce

```sh
pixi run pytest tests/test_tt_warm.py tests/test_tt_tape.py
pixi run python scripts/bench/kernel_tasks.py row_softmax <tree of an arm> <new workspace>
cd <new workspace> && ./tt tt-warm run --tree . -m pytest -q -m device tests/test_row_softmax.py
```

`CLEAN=1` makes `chip_sum` and `row_norm` without their faults, so their tests pass.

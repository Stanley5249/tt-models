# tt-warm

`tt-warm` keeps one Python process alive that holds the card. Scripts run in it one after another, and the mesh and the weights stay on the device between them. A benchmark that needs 23 s in a new process takes 4 to 8 s. The [agent loop record](experiments/2026-12-18-agent-loop.md) has the measurements.

```sh
pixi run tt-warm run scripts/bench/steps.py inkling2 --rows 8
pixi run tt-warm run -m pytest -q -m device
```

`--tree model/try1` runs the sources of another checkout. Scripts need no changes. Each one starts with its own arguments, environment, folder and freshly imported sources, so edits of Python files and kernels always count. The first command starts the process. It ends after 15 minutes without work, or 2 s after another program asks for the card while it is idle. `tt-warm stop` ends it after the commands that wait for it.

## Compare many ideas with one command

`tt-warm compare` copies `src`, applies one change per variant, runs all of them and prints verdicts. Put every idea that you have into one command instead of testing them one by one.

```sh
pixi run tt-warm compare \
    --grid 'ff_reader.cpp:kDepth = 3=>kDepth = {}' 2 4 5 \
    --try no-barrier no-barrier.patch \
    --try both 'ff_reader.cpp:kDepth = 3=>kDepth = 4' 'routes.py:STEPS = 40000=>STEPS = 80000' \
    -- scripts/bench/steps.py inkling2 --rows 8
```

- `--try NAME EDIT...` is one variant. An edit is `FILE:OLD=>NEW`, a patch made with `git diff`, or the folder of another checkout. FILE is the end of a path in `src`, and OLD must occur exactly once in it.
- `--grid EDIT VALUE...` makes one variant per value, which replaces `{}`.
- `--least 0.1ms` or `--least 0.3%` is the smallest change that matters to you. A change close to it takes the most runs.
- The command blocks until all verdicts are known. Expect 6 to 10 s per run, and 2 to 3 runs per variant. Every finished run prints a line.
- A run that takes three times as long as the base plus 45 s counts as a hang. That variant fails, and the others go on. `--timeout` sets another limit.

The result has one row per variant:

| Verdict            | Meaning                                                               |
| ------------------ | --------------------------------------------------------------------- |
| `faster`, `slower` | The whole interval `change_ms` +/- `margin_ms` lies beyond `--least`. |
| `same`             | The whole interval lies within `--least`.                             |
| `unclear`          | Four rounds did not settle it, so the change is close to `--least`.   |
| `failed`           | The note has the first error. Cases that ended before it have rows.   |

`OUTPUT DIFFERS` means that the steps computed something else than the base, so the change also affects the results.

### Use your own benchmark

Any script works that appends JSON lines to the file named by `$TT_WARM_REPORT`, with the time of every step and what the steps computed:

```json
{
  "name": "4 users",
  "ms": [31.2, 31.4],
  "output": [
    [17, 4],
    [9, 2]
  ]
}
```

All variants must take the same steps on the same inputs. Feed the model fixed tokens, not its own output.

## What to trust

- **Timing.** `tt-warm` puts the host thread and TTNN's reader on one fast core. Runs of the same code then differ by about 0.001 ms on Gemma 4 and 0.02 ms on Inkling 2, against 0.1 ms or more in plain processes. Absolute times therefore differ a little from those of a plain process or a server. Compare only times from `tt-warm`.
- **Isolation.** After each command, traces, sub-devices and programs are removed. If device memory is still in use, the next command gets a new process. A checksum over all weights detects a command that wrote to them. That command fails with exit code 70.
- **Hangs.** A program whose cores make no progress for 10 s counts as hung. Set another limit with `TT_WARM_HANG=3`, or `0` for none. tt-metal then runs tt-triage while the cores still wait, the command ends, and `tt-warm` prints where the cores wait, by kernel, RISC-V and source line, and which circular buffers hold pages:

  ```text
  tt-warm: a program hung, see /run/user/1000/tt-warm/hang/report.json, so the next command gets a new process
  running: op 8 GenericOpDeviceOperation on 16 cores
  where the cores wait:
    sum_add_compute trisc0, 16 cores: model/try1/src/.../kernels/sum_add_compute.cpp:12 in cb_wait_front
        cb_wait_front(1, 1);
    sum_add_reader ncrisc, 16 cores: outside a kernel, in wait_for_brisc_notification: finished, or not started
  circular buffers that hold pages:
    16 cores: CB 1 holds 0 of 8 pages (8 pushed, 8 popped); CB 2 holds 0 of 8 pages (8 pushed, 8 popped)
  ```

  Here the compute kernel waits for a ninth page that the reader, which has finished, never pushed. The op that waited raises in the script, so its traceback names the Python call. The raw output of tt-triage stays beside the report.

- **Failures.** After a crash or a hang, the next command resets the card and starts a new process, which takes about 14 s. A command that hangs on the host ends after `--timeout` and 10 s more. Without a timeout, the next client ends a process that has not answered for 5 minutes.

Use a new process (`tt-warm run --fresh`) for the final numbers of a record and for start-up time. A profiler must set up the device itself, so it needs `tt-warm stop` first. Profile only the variant that you want to understand.

## How it works

A run in a new process spends its time on imports, the mesh, weights and kernels. `tt-warm` keeps a part of each:

| Cost | What stays |
| --- | --- |
| Imports | Installed packages. Modules of source trees are imported again. If an installed package still holds one of their classes, an edit of that file starts a new process. |
| Mesh | `ttnn.open_mesh_device` returns the open mesh when the options are equal. |
| Weights | `ttnn.load_tensor` returns the tensor that the last command loaded from the same file. |
| Kernels | tt-metal names built kernels after the path of their source, so a copied tree compiles everything again. `tt-warm` gives each kernel a path that names its contents, and equal kernels of all trees share it. |

Programs and traces do not stay, because their addresses depend on everything allocated before them.

## What it leaves out

These were part of `tt-warm` or next to it until December 2026. The branch `feat/kernel-bench` keeps their code.

- **tt-tape.** It recorded every op of a step, compared it with a reference op by op, and replayed one function on saved inputs. Lockstep named the right op for all seven planted faults, but in [blinded tests](experiments/2026-12-18-kernel-tape.md#blinded-test-find-the-change-that-breaks-the-outputs) agents found the bug as fast by reverting a suspect line and running one `compare`: 3.6 minutes without it and 4.1 with it. No agent of the [kernel benchmark](experiments/2026-12-18-kernel-bench.md) used it. Replay predicted whole steps with a correlation of 0.78, so every gain still needed `compare`. It was 2,072 lines. To find the op that differs now, compare base, change and a revert of the suspect edit. `OUTPUT DIFFERS` says whether a revert restores the output.
- **`serve`.** It ran vLLM's engine in the warm process and started a server in 12 to 22 s instead of 25 to 35 s. Servers start a few times per session, so the saving was small, and the hooks into vLLM's process start broke with its internals. Start servers with the [recipes](serving.md).
- **`history`.** It kept every comparison in one file per machine, and one benchmark run read the notes of the run before it. Write what you tried in the experiment record instead.

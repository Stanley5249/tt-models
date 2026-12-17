# How fast can an agent test ideas?

2026-12-18, one N300d, branch `feat/agent-loop`. We kept the card, the weights and the kernels alive between runs with [`tt-warm`](../tt-warm.md) and measured what that changes for an agent that tunes a model.

A repeated run takes 5 s instead of 21 to 29 s. An agent with a list of changes to judge needs about 40% less time than with one process per run, and it makes fewer mistakes on small changes. We hoped for ten times as many tested ideas per hour and 80% less time. We did not reach either, and [the reasons](#what-we-did-not-reach) are below.

## Where the time went before

We added up 20 earlier sessions on Gemma 4, Qwen4, Inkling 2 and the profiler, with 102 hours of active time.

| Part                                                      | Share |
| --------------------------------------------------------- | ----: |
| The agent itself: planning, writing code, reading results |   34% |
| Commands on the card                                      |   27% |
| Waiting for validation and benchmarks                     |   15% |
| Polling and sleeping                                      |   10% |
| Starting servers                                          |    6% |
| Everything else                                           |    8% |

We sorted commands by rules, and 8 of 40 that we checked by hand were in the wrong row. So neighboring rows are rough.

If every command on the card and every server start took no time, the sessions would still take two thirds as long. Faster runs alone cannot save 80%. The agent must also take fewer turns, which is why `tt-warm compare` takes all ideas in one command.

## What a run costs

One Inkling run with 60 timed steps, in seconds. The model code is the same in all columns.

| Part | New process, sources in a new folder | New process, sources known | `tt-warm` |
| --- | --: | --: | --: |
| Imports and mesh | 2.6 | 2.7 | 0.0 |
| Model and weights | 4.7 | 4.4 | 2.4 |
| Prefill and recording the traces | 24.1 | 0.7 | 0.5 |
| 60 steps | 1.9 | 1.9 | 1.9 |
| Whole command | 34.1 | 10.3 | 5.5 |

A new folder is expensive because tt-metal names a built kernel after the path of its source, so a copied worktree compiles every local kernel again. `tt-warm` names kernels after their contents. Start-up, which is everything but the steps, falls from 32.2 to 3.6 s, or 89%. Compared with the second column it falls by 57%.

Of the 2.4 s that remain for the model, 1.3 s build the drafter's tables in the memory of the host.

Two changes also help plain processes. The result of the core search is on disk now, and weights are read without clearing the memory first. An older checkout needs 29 s for a similar run with 200 steps.

## How well runs repeat

The same code, ten runs each, standard deviation of the mean step in ms:

| Step                 | New process | `tt-warm` |
| -------------------- | ----------: | --------: |
| Gemma 4, 1 sequence  |       0.087 |     0.001 |
| Gemma 4, 4 sequences |       0.073 |     0.019 |
| Inkling 2, 1 x 8     |       0.052 |     0.054 |

In new processes, Gemma's step takes either 9.25 or 9.43 ms. TTNN has a thread that waits for the device, and the time depends on the CPU cores where it and the main thread land. `tt-warm` puts both on one fast core. The 0.019 and 0.054 come from one slow run each. Without it they are 0.002 and 0.03.

To see a change of 0.1 ms with 99% confidence, Gemma with one sequence needs about ten runs per version in new processes, or 220 s. One run of 6 s is enough in `tt-warm`. For Inkling it is four runs either way, so `tt-warm` only saves the start-up, 20 instead of 110 s.

## Blinded test: judge a list of changes

Agents of one kind, GPT 6.3 Astra at medium effort, got a folder with the model, a benchmark, one tool and a list of changes. They did not know of the other tools or the purpose. We knew the right answers from earlier work. Two or three agents worked with each tool, one at a time.

- Inkling: seven changes. Four are queue depths. Three need new code in two kernels.
- Gemma: twelve changes, at batch 1 and 4.

"Clear" verdicts leave out changes of 0.05 to 0.15 ms, because the limit for "neutral" was 0.1 ms.

| Task | Tool | Minutes | Right | Clear and right | Mean error, ms | Turns | Output tokens |
| --- | --- | --- | --- | --- | --: | --- | --- |
| Inkling | One process per run | 7.6, 8.5 | 6, 5 of 7 | 5, 5 of 5 | 0.13 | 43, 54 | 6.5k, 6.4k |
| Inkling | Recorder with trials | 5.9, 3.7 | 5, 7 of 7 | 5, 5 of 5 | 0.08 | 23, 25 | 4.2k, 4.1k |
| Inkling | `tt-warm` | 5.0, 3.5, 5.7 | 5, 6, 6 of 7 | 5, 5, 5 of 5 | 0.07 | 42, 18, 30 | 6.0k, 3.9k, 5.4k |
| Gemma | One process per run | 7.0, 5.1 | 21, 20 of 22 | 17, 15 of 17 | 0.03 | 26, 38 | 3.8k, 4.1k |
| Gemma | Recorder with trials | 6.3, 6.8 | 22, 22 of 22 | 17, 17 of 17 | 0.006 | 39, 22 | 4.3k, 3.0k |
| Gemma | `tt-warm` | 13.3, 4.1, 3.8 | 22, 22, 22 of 22 | 17, 17, 17 of 17 | 0.004 | 42, 10, 12 | 4.6k, 1.7k, 2.0k |

The recorder with trials is our profiler. It switches between kernel versions inside one run and compares the time of programs on the device.

The first `tt-warm` agent of each task had an early version, and both lost time to hangs. One change leaves a program on the card that waits forever. The process was then stuck in a TTNN call that keeps Python's lock, so our watchdog thread could not run, and the agent waited about ten minutes. A restart of the test session also interrupted that run. Now such a run ends after 8 s.

Without these two runs, both tasks together took 8.5 minutes with `tt-warm`, 14.1 with one process per run and 11.3 with the recorder. The recorder is as good as `tt-warm` for changes inside a kernel. `tt-warm` is better when a change touches Python code or sizes of buffers, because those need a run each.

We repeated one run because an idle `tt-warm` of the agent before held the card. An idle process now gives the card up when another program waits.

## Blinded test: find improvements

The same agents got the older Inkling model, which still reads the down projections 4 units ahead, and ten minutes to make its step faster with equal output. Two agents worked with one process per run, two with `tt-warm`. We measured all final versions again in one comparison.

| Tool | Ideas tested | Minutes | Ideas per minute | Measured gain of the final version |
| --- | --: | --: | --: | --: |
| One process per run | 20 | 9.5 | 2.1 | 0.67 ms |
| One process per run | 13 | 10 | 1.3 | 0.72 ms |
| `tt-warm` | 40 | 5.5 | 7.3 | 0.60 ms |
| `tt-warm` | 53 | 10 | 5.3 | 0.86 ms |

The run with 5.5 minutes stopped early, because the account for the agents ran out of credits. Its results up to then were complete.

With `tt-warm`, agents tested 3.5 times as many ideas per minute and tried more combinations, but the final versions differ less. All four agents found the largest gain, two down reads ahead instead of four, which saves about 0.6 ms. The rest is 0.1 to 0.25 ms. Two tests per tool cannot show whether `tt-warm` finds better versions.

With both tools, agents noticed when the output changed. `tt-warm` flagged nine such variants for the two agents, among them the most promising one, a convolution with one tile per core, which saved 0.4 to 0.65 ms.

## Serving

`tt-warm serve` runs the engine of `vllm serve` in the warm process. Seconds until the server answered `/health`, and the text of two greedy requests:

| Model     | New process | `tt-warm`, first | `tt-warm`, next |
| --------- | ----------- | ---------------: | --------------- |
| Gemma 4   | 35, 28      |               42 | 22, 20          |
| Qwen4     | 166, 25     |               74 | 17, 12          |
| Inkling 2 | 33, 23      |     not measured | 14 to 16        |

The text was the same in every case. The first `tt-warm` start compiles the kernels once more under their new names. The first Qwen4 start in a new process also compiled them. The frontend of vLLM still takes about 11 s, because it starts as a process of its own.

Weights stay on the card only if the backend lets go of the model at shutdown. That needs [vllm-tenstorrent `22a10bd`](https://github.com/Stanley5249/vllm-tenstorrent/commit/22a10bd39033200f211cc6dd7d9d557e66be691e). Without it, every start of a server begins a new process.

## What we did not reach

| Goal | Result |
| --- | --- |
| 10 times as many right answers per hour | 1.7 times on the lists, 3.5 times as many ideas in the open test. |
| 90% less repeated compilation and start-up | 89% for sources in a new folder, 57% for known sources. No weight is read twice and no kernel is compiled twice. |
| 80% less time for a whole task | 40%. |
| No loss of quality | Reached. No clear verdict was wrong with `tt-warm` or the recorder. With one process per run, 2 of 44 were wrong. |

Past sessions started about 20 runs with a changed model per active hour. Agents with `tt-warm` judged about 130 changes per hour from a list, and tried 320 to 440 per hour of their own. This is no fair comparison, because the old sessions also had to find and build their ideas.

On these lists, the card is still the limit. In the last four runs with `tt-warm`, comparisons took 83 to 87% of the time, and agents wrote the next change while one ran. A run takes 5 to 6 s, a variant with new kernels 2 to 4 s more, and unclear variants run up to four times.

What could still help:

- Fewer steps per run for models that repeat as well as Gemma. 100 steps at two batch sizes take 2.6 of 5.7 s.
- Compile the kernels of the next variant while the card runs this one. A variant with a new kernel takes 2 to 4 s longer.

## What did not work

- **A sum over all weights as a check.** It misses two words that change places. The checksum now depends on the position and the bank of each word.
- **Pinning only the main thread.** The thread of TTNN still moves between cores. Both must be pinned, and one shared core is faster than two.
- **Importing vLLM again for every server.** Torch refuses to register vLLM's types twice, so vLLM stays imported.
- **A watchdog thread in Python.** See above. `faulthandler` has a timer in C that needs no lock.

## Found on the way

The current Inkling model has one more gain to check. `DramLinear` reads up to 22 rows of tiles at once. With 3 or 6, a step of one lane and eight rows takes 0.17 ms less, and a step of 4 x 4 0.22 ms less, from 31.89 and 51.82 ms, with equal output. Gemma does not change. We did not change the model here, because this needs the quality checks first.

## Reproduce

```sh
pixi run tt-warm compare --least 0.1ms \
    --grid 'dram_linear.py:in (22, 16, 11, 8, 4=>in ({}' "3, 6, 22, 16, 11, 8, 4" "6, 22, 16, 11, 8, 4" \
    -- scripts/bench/steps.py inkling2 --lanes 4 --rows 4
pixi run tt-warm compare --least 0.1ms \
    --grid 'prefetch.py:RING_SLOTS = 20=>RING_SLOTS = {}' 16 26 \
    --grid 'prefetch_reader.cpp:DEPTH = 2=>DEPTH = {}' 1 3 4 \
    -- scripts/bench/decode.py --batches 1 4 --kind greedy
```

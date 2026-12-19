# Inkling 2 Mini decode, from 63 to 33 ms per step

2026-12-17, checkpoint `5703cc`, one N300d, branch `feat/inkling2-serving`. The [first device version](2026-12-16-inkling2-device.md) decoded one token per step. The served model verifies up to seven drafts per step, so this record measures steps of eight rows in one sequence at 4K tokens of context.

All times with several lanes in this record come from lanes with the same text. Lanes share experts then, so [real requests take longer](2026-12-17-inkling2-serving.md#more-requests).

The checkpoint has a drafter, so two things decide the speed: the time of a step and the drafts that survive it.

## The time of a step

Every row below started from a recording by the flight recorder, and we wrote down the expected change first when we could derive one.

| Change | What the recording showed | Measured |
| --- | --- | --- |
| Give the down projections of the experts 18 cores of their own | Workers unpack a weight tile in 64 cycles, so 24 workers cannot keep up with the DRAM | Experts 21.1 to 17.7 ms per step |
| Keep the rows of a step in tiles of their height, and run each stage of the attention in one program | Full tiles made most of the math process dead rows | Step 63 to 37 ms |
| Send each partial sum over Ethernet as soon as it is ready | The gateway waited for all of them | Exchange 28 to 12 us |
| Keep 16 candidates per row in the head instead of 64 | A heap on a RISC-V core set the pace | Head 1.61 to 1.07 ms |
| Run the host's math on one thread | Waking the thread pool took longer than the math | Host part of a round 985 to 136 us |
| Stop drafting when the chance of the next draft falls below 0.4 | Each row adds about 1.8 ms, because it selects more experts | Predicted 5 to 12% more tokens per second |
| Project the attention's input in the program that computes it | The DRAM was idle until the input was ready | Step 34.2 to 33.7 ms |
| Read the down projections 2 units ahead instead of 4 | 9 MB of reads were queued, and 0.5 MB keep the DRAM busy. The queue of 34 us per bank delayed the gate and up projections | Step 33.7 to 32.8 ms, with four lanes 39.0 to 37.1 ms |

## The drafts that survive

In live sampling at temperature 1, the target accepted 84% of the first drafts but only 64 to 67% of each later one. The drafter claimed far more: where it gave a second draft 88%, the target accepted 39%.

We looked for the fault from both ends. Reading the same tokens in a prefill pass gave the same probabilities as the steps, with a total variation distance of 0.008, so the target was right. The reference drafter at the same anchors agreed with the device on the first draft (distance 0.02) and drifted on later ones (0.09 to 0.20).

The cause was the list of candidates. The drafter's block ranks the vocabulary, and then a recurrent net corrects each draft for the one before. The correction ran on the host and saw only the 64 tokens that the block ranks highest. From the second draft on, the block does not know the draft before, so the right token is often not among them.

| Candidates | Share of the corrected probability they hold, second to seventh draft |
| --- | --- |
| 64 from the block | 84, 79, 75, 69, 72, 64% |
| 128 from the block | 88, 84, 78, 72, 74, 71% |
| 64 from the block, 128 likely successors of the draft before | 99.7, 99.3, 98.6, 98.2, 97.7, 96.9% |

The successors come from a table of 128 tokens for every token of the vocabulary, computed once from the weights. The host scores them with the block's output, which takes 71 us per draft. The table and the output embedding stay in memory.

In a recording of four busy clients, the host took 500 us per draft, but the same code took 200 us in a benchmark. Both tensors were files mapped into memory, so every new token cost page faults. In the server, the lookup in the table alone took 37 to 150 us per draft, and it takes 5 us from memory. A draft now takes about 250 us with any text. Four clients that write code decode at 43.6 tokens per second each instead of 43.1 with a warm page cache, which is close to noise. New text gains more.

| 30 recorded Pi prompts, temperature 1 | Before | After |
| --- | --: | --: |
| Accepted, given that all earlier drafts were | 84, 67, 65, 64, 67, 64, 64% | 85, 81, 79, 79, 81, 80, 82% |
| Tokens per round, with the best cutoff | 3.2 | 4.2 |
| Decode | 98 tok/s | 120 tok/s |

The better drafts also moved the best cutoff from 0.4 to 0.2. The first version of this table came from 7,900 live rounds, the second from 2,100 rounds on the recorded prompts, so part of the difference may come from the text.

## What did not help

These looked good on paper. We removed the code and keep the numbers.

| Idea | Expected | Measured | Why |
| --- | --- | --- | --- |
| Load the output projection of the attention into spare L1 ahead of time | Hide its 56 us per visit | Step 34.16 to 34.6 ms | Not proven. The other programs of a visit also read DRAM, and the early reads probably delay them |
| The same for input and output projection | Hide both | Step 34.16 to 35.85 ms | Same |
| One program for the experts, their input and their router | 70 to 90 us less per visit | 460 instead of 427 us | The input is ready 15 us later than alone, and ranking with two rows per core takes 17 us |
| In that program, load the experts that the previous loop pass or step chose | 33 us to recover | 440 us | Ten guesses hit 7 of 24 experts |
| One program for three inputs and their projection | Same gain as for one input | 146 to 153 instead of 115 us | The spare cores lie far apart, and the rounds of `read` exchange data between all of them |
| Draft by looking up the last tokens earlier in the text | More tokens per step for code | 96.5 to at most 99 tok/s in one session, simulated | Most repeats are short, and the model's own drafter finds them too |

Reads that start early help only if the DRAM would be idle, and if starting them does not delay the input that the program waits for. A recording of one program shows the first and not the second. We found out about the second only by building it.

## What limits a step now

The experts read about 24 different experts per visit at five rows, and 32 at eight. One expert holds 2.24 MB per chip. A step has 48 visits, so the weights of the experts alone are 2.6 GB per chip at five rows. At the 243 GB/s that the best program reaches this takes 10.6 ms, and 14 ms at eight rows.

| Part of a visit | Time | Bound by |
| --- | --: | --- |
| Experts | 358 us | DRAM for 60% of it, then the start and end of the program |
| Input of the attention and its projection | 56 to 115 us | Exchange between cores, then DRAM |
| Input of the experts | 45 us | Exchange between cores |
| Router | 24 us | Ranking on RISC-V cores |
| Attention, output projection and convolutions | about 180 us | Many short programs |

The looped layers are the reason why Inkling is slower than Gemma 4 and Qwen4, which have 30 and 40 layers. See [the comparison](2026-12-17-inkling2-serving.md#why-is-it-slower-than-gemma-4-and-qwen4).

## A bug in tt-metal

The fused programs crashed the host at random. A circular buffer on a core without kernels, with a higher index than all buffers on cores with kernels, makes tt-metal write past its own table, because it sizes the table by the cores that have kernels. [`kept`](../../src/tt_models/common/ops/companion.py) places such a buffer only on cores that run something.

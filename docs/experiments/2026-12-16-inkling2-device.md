# Inkling 2 Mini on an N300d

2026-12-16, checkpoint `5703cc`, one N300d, branch `feat/inkling2`. Inkling 2 Mini runs 24 layers in 48 visits: layers 6 to 17 repeat three times, and the second and third pass read messages from the pass before. Each chip holds half of every expert in BFP4. The other weights that we store in fewer bits than the checkpoint use BFP8.

The model is not connected to vLLM yet. All speeds below come from scripts in this repository.

## Accuracy

We compare with [`reference.py`](../../src/tt_models/models/inkling2/reference.py) on the CPU, over one text of 1,280 tokens.

| Check | Result |
| --- | --- |
| Next token after prefill, 8 positions | 7 match. KL divergence is 0.0000 to 0.0483. |
| Next token of a traced decode step, 4 users with 100 steps each | 92% to 96% match |
| Median error of the residual stream after a visit | 5% to 17% |

The error after the first visit is already 5%, and the attention before it contributes 1%. The rest comes from the 4-bit experts. The checkpoint stores them in a 4-bit float format that BFP4 cannot represent exactly, and BFP8 experts would not fit in memory. One text cannot show how much this costs on a benchmark, so that check is still open.

One bug was worth a rule. The first write to a cache tile now clears its other rows, because uninitialized memory can hold an infinity and the mask of the attention cannot hide it.

## Decode, one change at a time

Four users at about 1,000 tokens of context. Before each change we read a recording of the last version, named the cause, and wrote down the expected change. Times are the device time of a step, from recordings.

| Change | Evidence | Expected | Measured | Step after |
| --- | --- | --: | --: | --: |
| First version |  |  |  | 140.5 ms |
| Read only the live row's part of the distance table | 610 KB per core and call, 66 of 561 tiles in use | -19 ms | -13.7 ms | 126.7 ms |
| Compute `exp` for 4 rows instead of 32 | SFPU busy for 45% of the op | -5.5 ms | -5.5 ms |  |
| Store projections in BFP8 | 35 MB read per visit | -7 ms | -12.5 ms | 107.5 ms |
| Split single-row norms over 9 cores | 479 norms on one core each | -16 ms | -8.8 ms | 98.7 ms |
| One program for the input of a sublayer | 2,057 ops take 42 ms, most on 1 to 4 cores | -26 ms | -28.7 ms | 70.0 ms |
| One program for a convolution step | 60 us per convolution for 4 products per value | -7 ms | -7.3 ms |  |
| Spread wide projections over all cores | 8 of 64 cores used, limited by math | -5.5 ms | -1.9 ms | 60.8 ms |

Every change gave a gain that was larger than the noise. The share of tokens that match the reference stayed between 90% and 96%. The expectations were off by up to a factor of three where we guessed the speed of a TTNN program that we had not measured: the split norm takes 27 us instead of 8, and the 1D matmul reads 157 GB/s instead of 245.

This was a first version with large mistakes in it. The result says little about how the method does when the easy gains are gone.

The experts are now at their limit. A call reads 72 MB in 299 us, and DRAM needs 292 us. What remains is 8 ms of attention, 9 ms of sublayer inputs, 10 ms of projections and 4 ms of routing.

## Concurrent Pi agents

`scripts/bench/inkling2_agents.py --turns 6` replays four captured Pi sessions at once, 24 requests with prompts of up to 8,938 tokens. The conversations keep their state between turns.

|  | First version with split norms | After the last change |
| --- | --: | --: |
| Output of all agents | 21.3 tok/s | 30.7 tok/s |
| Decode per agent, median | 7.4 tok/s | 11.1 tok/s |
| Time to the first token, median | 1.43 s | 1.47 s |
| Time to the first token, 95th percentile | 6.4 s | 6.1 s |
| Duration | 195 s | 136 s |

The first recording showed 148 s in decode steps and 47 s in steps with prefill, so we worked on decode. Prefill is the next target for the first token. A pass of 256 tokens takes 340 ms.

Two ideas for prefill ended without an experiment:

- The host spends 28 us on each of the 6,800 ops of a pass, which looked like the limit. The recording shows that the chip is idle for only 14 ms of a pass, so a faster host would not help.
- Passes of 512 tokens would share the expert reads of 56 ms. These agents add 221 tokens per pass on average, so few passes would get longer.

## Limits

- The attention state of a sequence cannot go back, so a conversation can only continue where it stopped. Prefix sharing between agents would need snapshots, as for Qwen4.
- There is no sampling, tool parser or vLLM backend.
- The longest context we ran is about 9,000 tokens.

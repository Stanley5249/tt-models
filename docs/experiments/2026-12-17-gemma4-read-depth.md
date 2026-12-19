# Reads in flight for the Gemma 4 experts

2026-12-17, one N300d, branch `feat/inkling2-serving`. Splitting the experts for Inkling 2 (`c07ec89`) made Gemma 4 decode at batch 4 about 1 to 2% slower than main, with the same output. This record explains why and fixes it.

## Finding the cause

In `FeedForwardOp`, 24 workers read gate and up weights from 12 DRAM banks, two workers per bank. 18 of them also read the down projections. The slower commit let these workers keep four down reads in flight and three gate/up reads.

The wall clock could not separate the candidates, because two runs of one build differ by about 2%. A sweep over the read depth with the decode benchmark showed no effect. The [flight recorder](https://github.com/Stanley5249/tt-metal/blob/279216d20df6f2351db42e88bbfa90f43b41c933/fork/maintenance.md#flight-recorder) repeats the mean time of the program to within 0.1 us, and it put the whole difference into the experts program. Swapping one kernel at a time then pointed to the reader.

Mean time of the experts program on chip 0 at batch 4:

| Build                                                        | us    |
| ------------------------------------------------------------ | ----- |
| main                                                         | 247.4 |
| The slower commit: gate/up 3 in flight, down 4               | 256.2 |
| The slower commit with the writer and the hub of main        | 256.3 |
| The slower commit with the reader of main                    | 247.4 |
| Gate/up 1, down 4                                            | 255.9 |
| Gate/up 2, down 2                                            | 246.8 |
| Gate/up 2, down 1                                            | 242.9 |
| Gate/up 3, down 1                                            | 243.0 |
| Gate/up 3, down 4, and every finished read announced at once | 266.8 |

Only the depth of the down reads matters. Our explanation is that the down reads of one worker take bandwidth from the gate/up units of the other worker on the same bank, and the next batch waits for those units. We did not measure the queue of each bank to prove it. The last row was our first guess, that finished units waited too long in L1, and it was wrong.

## Result

With one down read in flight, the experts program is shorter at every batch size.

| Batch | Down 4, us | Down 1, us |
| ----- | ---------- | ---------- |
| 1     | 96.8       | 93.4       |
| 4     | 256.2      | 243.0      |
| 8     | 346.7      | 325.6      |
| 16    | 552.9      | 524.0      |

Decode step in ms, the median of three alternating rounds without the recorder:

| Batch | main  | Down 1 | Change       |
| ----- | ----- | ------ | ------------ |
| 1     | 9.39  | 9.43   | within noise |
| 4     | 15.23 | 15.18  | within noise |
| 8     | 19.81 | 18.86  | -4.8%        |
| 16    | 28.60 | 27.90  | -2.5%        |

The quick suite gives the logits and tokens of main. Qwen4 does not use this program.

Inkling 2 keeps two down reads in flight, because its down projections have cores of their own. Its experts take the least time with two, in us on chip 0 and with a text of its own for each sequence:

| Sequences and rows of each | Down 1 | Down 2 | Down 3 |
| -------------------------- | -----: | -----: | -----: |
| 1 x 8                      |  356.0 |  350.7 |  356.0 |
| 4 x 4                      |  642.4 |  626.8 |  633.1 |
| 16 x 1                     |  714.9 |  697.4 |  702.6 |

## Reproduce

    pixi run python scripts/bench/decode.py --batches 1 4 8 16 --kind greedy

Change `DOWN_DEPTH` in `feed_forward.py` to repeat the sweep.

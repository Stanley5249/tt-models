# Capture, replay and compare ops

2026-12-18, one N300d, branch `feat/kernel-tape`, Inkling 2 Mini with one lane of 8 rows. We built [`tt-tape`](../tt-tape.md) to answer two questions without running the whole model for every edit: which op computes something different, and how fast is a new version of one function on its real inputs.

Lockstep comparison found the right op for all seven faults that we planted, with no other op flagged, in one run of 5 to 45 s. Replay of a saved `DramLinear` call took 1.4 s instead of 28 s per variant in a full-step comparison, and gave the same output bit by bit. Its timing predicted the change of a whole step only roughly, with a correlation of 0.78. [Blinded agents](#blinded-test-find-the-change-that-breaks-the-outputs) found the bug in all six runs on three tasks, with or without `tt-tape`, and those with it were not faster: 4.1 minutes against 3.6. Reverting a suspect edit and running one `tt-warm compare` was just as quick, and the first cold run took most of the time in both groups.

## Recording a step

`tt-tape record` hooks `FastOperation.__call__`, which every TTNN op shares, `ttnn.generic_op` included. It reads every tensor that an op gets and writes.

| Version                                            |    Ops |  Time |   Size |
| -------------------------------------------------- | -----: | ----: | -----: |
| Whole run: load, prefill of 512 tokens and 6 steps | 11,236 | 180 s |  85 GB |
| One step, every value                              |  1,091 |  17 s | 6.4 GB |
| One step, unchanged values as references           |  1,091 |  10 s | 1.1 GB |
| One step, KV writes as patches                     |  1,091 |  10 s | 313 MB |

Of the 10 s, 4.4 s read tensors from the card, mostly the KV cache, which 120 ops of a step read. The step itself takes 32 ms in a trace and about 150 ms eager. Of the 1,091 ops, 556 allocate a buffer and 483 are `generic_op` programs.

Two warm runs of the same sources gave equal values for all 1,091 ops, bit by bit. Without that, no comparison would mean anything.

## Finding the op that differs

We planted four faults, each in a copy of the sources made with `tt_warm.variants`:

| Fault | Where |
| --- | --- |
| `layer-weight` | The output projection of layer 20 reads the weights of layer 21. |
| `kv-swap` | The kernel that stores keys swaps neighboring rows when it stores more than one. |
| `norm-scale` | The norm in the read kernel scales by a wrong factor. |
| `fidelity` | `DramLinear` multiplies at HiFi4 instead of HiFi2. Not a bug, but a change of numbers. |

The first attempt compared the changed run with the tape of the base and stopped at the first op whose output differed while its inputs did not. It named the right op only for `layer-weight`. For the other three it named an RMS norm at the end of the step: the faults had changed the KV cache and the state of the convolutions in the prefill and the earlier steps, so the inputs of the step's first ops already differed, and the rule could not apply until values happened to align.

Lockstep fixes this. Before each op runs, the recorder writes the reference's values of all its inputs to the card. Each op is then judged on its own, inside the real program, with its real layout and memory:

| Fault | First op named | Ops flagged in the step | Stop at the first | Whole step |
| --- | --- | --: | --: | --: |
| `layer-weight` | `w_out` of visit 44 (layer 20), with "weight L21 in place of L20" | 1 | 13.0 s | 14.6 s |
| `kv-swap` | `prepare_heads` of visit 0, the KV cache | 48 | 4.9 s | 18.4 s |
| `norm-scale` | `w_in` with its fused read, visit 0 | 108 | 4.8 s | 15.2 s |
| `fidelity` | `w_in` of visit 0 | 97 | 4.7 s | 14.6 s |

Every flagged op was an instance of the faulty program, and none was missing. `kv-swap` flagged every KV write, `norm-scale` every read, fused or not.

With a tolerance of 0, lockstep also flagged two KV writes in every run, with a relative error of 1e-76. The values that lockstep writes go through the host as bfloat16 and back to `bfloat8_b`, and a few tiny values change on the way. The default tolerance is therefore 1e-6. `fidelity` has an error of 4e-3, far above it.

## Replaying one function

`tt-tape capture` pickled the 96 `DramLinear` calls of one step with their inputs, in 23 s and 5.8 GB, mostly weights. `tt-tape replay` put each call's tensors back on the card, ran the function and compared its outputs and the inputs that it wrote. All 96 were equal to the real calls, bit by bit. Then it recorded the call in a trace and timed 1,000 replays: per call 0.104, 0.084 or 0.089 ms, by call site, with a spread of 0.0001 ms. Calls of one site take the same time in every layer, so one call per site is enough.

A replay of three calls took 1.4 s in a warm process and 3.3 to 5.6 s when the variant had new kernels to compile.

Two things kept an edit from counting at first. The pickled `DramLinear` held the chunk size that its `__init__` had computed, so a variant that changed that computation replayed the old one. `DramLinear` and `Placement` now rebuild themselves in `__reduce__`, and the replay names every class that comes back with its saved state. And `MemoryConfig.to_json` writes no shape for an ND shard, and `from_json` of its output ended the process, so the tool saves the fields itself.

## Does replay timing predict the step?

`DramLinear` reads its weights in chunks of rows, the largest of a list that divides the rows. We changed the list seven ways, replayed all 96 calls of a step for each, and compared the summed change with `tt-warm compare` of whole steps, which took 196 s for the seven:

| Variant            | Replay, ms |   Whole step, ms |
| ------------------ | ---------: | ---------------: |
| `(3, 6, 22, ...)`  |     -0.123 | -0.165 +/- 0.086 |
| `(6, 22, ...)`     |     -0.080 | -0.162 +/- 0.083 |
| `(8, 4, 2, 1)`     |     -0.047 | -0.041 +/- 0.063 |
| `(2, 1)`           |     -0.138 | -0.170 +/- 0.113 |
| `(1,)`             |     -0.131 | -0.114 +/- 0.092 |
| `(11, 8, 4, 2, 1)` |     -0.048 | -0.024 +/- 0.059 |
| `(4, 2, 1)`        |     -0.127 | -0.125 +/- 0.075 |

The correlation is 0.78, and the rank correlation 0.64. Replay agreed on the sign of every change and separated the two small ones from the five large ones. It halved `(6, 22, ...)`. The whole-step margins are as large as most differences between the five, so the test cannot rank them more finely.

Replay sees the program alone. In the step, other programs run before and after it, and some of `DramLinear`'s calls compute their own input in the same program. We did not test a change that helps the function and hurts its neighbors, such as [a faster exchange that delays later reads](2026-12-01-gemma4-ff-fusion.md).

## Blinded test: find the change that breaks the outputs

Three candidate changes each mixed harmless edits with one bug. Each agent got the base and the candidate sources, a task that asked for the file, op, kernel and visits of the bug and whether the other edits keep the outputs, and either `tt-warm` alone or `tt-warm` and `tt-tape`. The agents were GPT 6.3 Astra at medium effort, one at a time on the card, in folders with their own state and a shared kernel cache that already held every kernel of the candidates. They could not see this record or any other run.

| Candidate | Bug | Harmless edits |
| --- | --- | --- |
| A | `advance_compute.cpp` reads the taps of the convolution in reverse. | chunk list, `UNIT_DEPTH`, a comment |
| B | The expert call of `advance` in `model.py` passes `attn_taps` in place of `mlp_taps`. | the same |
| C | `inverse_norm` in `read_compute.cpp` passes `epsilon` and `scale` to `inverse_norm_live` in reverse order, after a hoist of both. | the same, plus two correct hoists and a rewritten loop in the kernels |

| Candidate | Tools          | Right |    Time | Commands | Card commands | Output tokens |
| --------- | -------------- | ----- | ------: | -------: | ------------: | ------------: |
| A         | `tt-warm`      | yes   | 3.6 min |       15 |             3 |         1,981 |
| A         | with `tt-tape` | yes   | 4.1 min |       11 |             3 |         1,546 |
| B         | `tt-warm`      | yes   | 3.7 min |       14 |             1 |         1,284 |
| B         | with `tt-tape` | yes   | 4.0 min |        8 |             3 |         1,393 |
| C         | `tt-warm`      | yes   | 3.6 min |       15 |             1 |         1,456 |
| C         | with `tt-tape` | yes   | 4.1 min |       12 |             1 |         1,902 |

All six named the right line and said that the other edits keep the outputs. Lockstep flagged 96, 48 and 108 ops for A, B and C, all instances of the faulty program.

The agents without `tt-tape` read the diff, guessed the bug, copied the candidate with only that line reverted, and ran `tt-warm compare` of base, candidate and fix once. Equal tokens for the fix answered both questions. The agents with `tt-tape` recorded the base, ran lockstep on the candidate and checked a fix the same way. Their answers named the first op and the number of programs that differed, which the others could only infer from the source.

In every run the first command on the card took 160 to 170 s, to start the worker, load the weights and build the routes. After that a lockstep run took 14 to 24 s and a three-tree `tt-warm compare` about 30 s. The tool saves nothing when the cold start takes three quarters of the task.

The test does not show where `tt-tape` helps, because every bug was one line of a short diff that an agent could find by reading and prove by reverting. That works when the reverted version is the reference. It does not when nothing can be reverted: a new kernel, a rewrite of a function, or a fault in a stack of edits that depend on each other. There, the op that `tt-tape` names is the only lead, but we did not test that case with agents.

## What it costs, compared with what we had

| Feedback after an edit | Before | With `tt-tape` |
| --- | --- | --- |
| Does a kernel compute the same? | `tt-warm run` says the output tokens differ, 6 to 10 s. A suite run gives KL in 30 s. Neither says where. | Lockstep names the op and layer in 5 to 18 s. |
| Is one function faster? | `tt-warm compare`, 2 to 4 runs of 6 to 10 s per variant, 28 s each for seven variants. A plain process needs 21 to 34 s per run. | Replay of one call per site, 1.4 s, or 3 to 6 s with new kernels. |
| Full-model runs to screen seven variants | 30 | 0, after one capture of 23 s |

Against the goals of the study:

| Goal | Result |
| --- | --- |
| 10 times faster feedback after an edit | 20 times for the time of one function against `tt-warm compare`, 4 to 7 times with new kernels. Timing a whole step still needs `tt-warm`. |
| 90% fewer full-model runs | 100% while screening variants of one function, but every gain still needs a whole-step confirmation. |
| 80% less time to find a numerical error | Not met. On one-line bugs in a short diff, agents with `tt-tape` took 4.1 minutes against 3.6 without. A cold start of 160 to 170 s dominated both. Lockstep takes 5 to 24 s after it. |
| No loss of correctness | Lockstep flagged no wrong op in seven faults and two unchanged runs. Replay matched all 96 real calls bit by bit. |

## Limits

- **Traces.** The recorder sees ops as they are enqueued, so it needs a step without a trace. `steps.py --eager` does this for Inkling 2, whose step runs the same code with or without a trace. Qwen4 and Gemma 4 keep the outputs of their traces and have no such switch yet.
- **Structure.** Ops are matched by op, calling function, scope and count. A change that adds or moves ops leaves them unmatched, and lockstep cannot feed them.
- **Programs beside the call.** A replay runs one function. A program that waits for another one that runs at the same time, such as a consumer of Gemma 4's prefetcher, would wait for ever. We did not try this.
- **Size.** A capture keeps weights by value: 60 MB per `DramLinear` call. A capture of a whole step would need the weight files instead.

## Reproduce

```sh
W="--window tt_models.models.inkling2.steps:Decoder.step --calls 5"
pixi run tt-warm run -m tt_tape record base.tape $W -- scripts/bench/steps.py inkling2 --eager --steps 1 --rows 8
pixi run tt-warm run --tree FAULT -m tt_tape record fault.tape --ref base.tape --lockstep --no-stop $W \
    -- scripts/bench/steps.py inkling2 --eager --steps 1 --rows 8
pixi run tt-warm run -m tt_tape capture calls --target tt_models.common.ops.dram_linear:DramLinear.__call__ \
    --calls 480-575 -- scripts/bench/steps.py inkling2 --eager --steps 1 --rows 8
pixi run tt-warm run --tree VARIANT -m tt_tape replay --json calls/call-*
```

The faults are the edits in `FAULTS` below, applied with `tt_warm.variants.make`:

```python
FAULTS = {
    "kv-swap": "keys_writer.cpp:part.from + done + r, old=>part.from + done + (r ^ (size > 1)), old",
    "norm-scale": "read_compute.cpp:inverse_norm_live(t, get_common_arg_val<uint32_t>(0),"
    "=>inverse_norm_live(t, get_common_arg_val<uint32_t>(0) + 0x00100000,",
    "layer-weight": "inkling2/model.py:out = ops.w_out(out, layer.w_out)"
    "=>out = ops.w_out(out, layer.w_out if visit.layer != 20 else self.layers[21].w_out)",
    "fidelity": 'dram_linear.py:MM_FIDELITY = ("MM_FIDELITY", "MathFidelity::HiFi2")'
    '=>MM_FIDELITY = ("MM_FIDELITY", "MathFidelity::HiFi4")',
}
```

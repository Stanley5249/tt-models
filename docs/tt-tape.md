# tt-tape

`tt-tape` answers two questions about a change to a model without running the whole model again and again:

- Which op computes something different, and in which layer?
- How fast is a new version of one function on the inputs that it gets in the real model?

It works on any script that enqueues TTNN ops, and runs best inside [`tt-warm`](tt-warm.md), which keeps the card and the weights. The [experiment record](experiments/2026-12-18-kernel-tape.md) has the measurements behind the numbers below.

If the bug is one edit that you can revert, a `tt-warm compare` of base, change and revert is as quick: in a [blinded test](experiments/2026-12-18-kernel-tape.md#blinded-test-find-the-change-that-breaks-the-outputs), agents found one-line bugs just as fast without `tt-tape`. Use `tt-tape` when there is no version to revert to, such as a new kernel or a rewrite, or when you need the op and layer.

## Find the op that computes something else

Record one decode step of the unchanged model, then run the changed sources against that tape:

```sh
W="--window tt_models.models.inkling2.steps:Decoder.step --calls 5"
pixi run tt-warm run -m tt_tape record base.tape $W -- scripts/bench/steps.py inkling2 --eager --steps 1
pixi run tt-warm run --tree model/try1 -m tt_tape record try1.tape --ref base.tape --lockstep $W \
    -- scripts/bench/steps.py inkling2 --eager --steps 1
```

The second command stops at the first op whose output differs and prints it with its scope, such as `visit 44/attention`, and the model code that called it. On Inkling 2 a step has about 1,100 ops. Recording one takes 10 s and 300 MB, and a lockstep run that stops early takes 5 s.

- `--window FUNCTION --calls N` records only inside the Nth call of a function, counted from 0. Without a window the recorder keeps everything, including the prefill, which is too much for a real model.
- `--eager` makes `steps.py` enqueue every op instead of replaying a trace. A recorder cannot see the ops of a trace.
- `--lockstep` gives every op the inputs that it had in the reference before it runs. Each op is then judged on its own, so a wrong op is found even when the state of the model, such as the KV cache, already differed before the window. Without it the run stops at the first op that differs, which is only the cause when the state was equal.
- `--no-stop` runs to the end and counts every op that differs. Lockstep then lists every call site of a wrong kernel, for example every layer's KV write.
- `--tol` is the largest relative error that counts as equal, 1e-6 by default. Block floats lose a few tiny values when they go to the host and back, so 0 reports noise.

`tt-tape diff base.tape try1.tape` compares two saved tapes and aligns them by call site, so an op that one version adds does not shift the rest. `tt-tape show base.tape --grep visit 3` lists ops.

Two runs of the same sources give equal tapes, bit by bit. Check that once for a new model before you trust a difference.

## Time a new version of one function

Save some calls of a function with their real inputs, then run the function of any source tree on them:

```sh
pixi run tt-warm run -m tt_tape capture calls --target tt_models.common.ops.dram_linear:DramLinear.__call__ \
    --calls 480-482 -- scripts/bench/steps.py inkling2 --eager --steps 1
pixi run tt-warm run --tree model/try1 -m tt_tape replay calls/call-480 calls/call-481
```

```text
calls/call-480: 0.1036 ms +/- 0.0001 per call in a trace, equal output
```

A replay opens no model. It puts the saved tensors on the card, runs the function once to compare every output and every written input with the real call, then records the call in a trace and times 1,000 replays. A warm replay of three calls takes 1.4 s, or 3 to 6 s with new kernels to compile. Calls of the same site with other weights take the same time, so one call per call site is enough.

When an output differs, the replay explains how, with `tt_tape.explain`. Use it in your own checks too: `assert_close(got, want)` raises with the same text.

```text
out0: 2023 of 32768 values wrong (6.17%), rtol 0.02, atol 0.01. Worst at [0, 0, 60, 69]: got -2.593, expected 2.16. PCC 0.94036
2 of 32 tiles of 32x32 differ: 2 holds another tile of the expected output
2 tiles hold the expected tile (+0, -1) tiles away: tile (r, c) holds (r+0, c-1)
tile map (...):
  plane 0-1 of [2, 1]:
       0 ........
       1 ..>.....
```

It names tiles that hold one value, as an unwritten buffer does, tiles that hold another tile or their own transposed, faces, rows or columns of every wrong tile, a common factor, NaN, chips or heads that are all right, and differences small enough to be rounding. A value is wrong when it differs by more than `atol + rtol |want|`, with `atol` 1% of the root mean square of `want` by default.

The arguments are pickled. TTNN tensors are saved by value, the mesh is replaced by the replaying process's mesh, and core coordinates and memory configs are rebuilt. An object that holds sub-devices or semaphores needs a `__reduce__` that builds it again, as `Placement` has. An object without one comes back with its saved attributes, so an edit of its `__init__` does not count: `DramLinear` has a `__reduce__` for that reason. The replay prints such classes as `frozen`.

## What to trust

- **Ops of the same version.** Lockstep found the right op for a wrong weight in one layer, swapped rows in a KV write kernel, a wrong scale in a norm kernel and a changed math fidelity, with no other op flagged.
- **Changed structure.** Ops are matched by op name, calling function and scope, and then by count. A change that moves an op to another function, or adds a scope, leaves it unmatched. `diff` lists such ops as missing or extra.
- **Large tensors and weights.** Tensors above `--limit-mb` keep no value and are not compared. Weights are compared by the file that they came from.
- **Replay timing.** A replay times the function alone. Nothing runs beside it, and its inputs are ready. On seven ways to read `DramLinear` weights, replay predicted the change of a whole step with a correlation of 0.78, and ranked them with 0.64. It separated the large gains from the small ones, but halved one of them. Confirm a gain with `tt-warm compare` before you build on it.
- **Fused programs.** When a program computes its own input, as `DramLinear` does with a `maker`, the replay times both together.

## How it works

Every TTNN op, `ttnn.generic_op` included, is a `FastOperation`, so one hook on its class sees them all. The recorder reads every tensor that an op gets and every tensor that it returns, and for `generic_op` and ops that return nothing, every tensor that it may have written. A value that did not change is stored as a reference to the last one, and a large tensor with a few changed elements, such as a KV cache, as a patch. Buffers fresh from `allocate_tensor_on_device` hold old memory and are not read.

The scope comes from `tt_models.common.timeline.scope`, which keeps the names of open scopes.

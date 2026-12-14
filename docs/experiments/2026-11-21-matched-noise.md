# Why decode KL rose after changing the prefill all-reduce

Mean KL rose from 0.421 to 0.457. Replaying the same perturbations across commits traced the change to rounding in the prefill reduction.

These runs predate the [BOS correction](2026-12-05-gemma4-accuracy-protocol.md). Compare KL only within the same protocol.

`327b29c` keys `compare.py`'s embedding noise to each call's tokens. Before, it drew from one generator, so the trace warm-up's extra embed call shifted every later draw and runs were not comparable across commits. `scripts/compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <seed>`, seeds 1-3, and a per-commit bisect at seed 2.

| Code                                    | Mean KL | Mean top-1 |
| --------------------------------------- | ------: | ---------: |
| `2a525b3` (round-2 model, current deps) |   0.421 |      0.777 |
| `1d61c2b`                               |   0.457 |      0.758 |

Seed 2 per commit: 0.426 at `b82754d`, 0.479 from `26f078d` on, and 0.428 with prefill reverted to `ttnn.all_reduce`, bitwise the round-2 result. The whole difference comes from the prefill reduction ([trace safety](2026-11-21-trace-safety.md)): the gather plus local sum differs from `ttnn.all_reduce` in 0.5% of values and stays within the BF16 rounding bound (max error 0.0156 against 0.0176). Prefill-only KL at 512 tokens moved the other way (0.384 -> 0.319, seed 0).

Not a regression: an ulp-level reordering of the same math, which the [noise floor](2026-11-17-accuracy-noise-floor.md) predicts. Three seeds cannot exclude a small effect. Accuracy runs from here on use matched noise.

Use the [matched runs](2026-11-21-matched-noise/matched-noise/README.md) for comparisons. The [stateful runs](2026-11-21-matched-noise/stateful-noise/) consumed noise in call order.

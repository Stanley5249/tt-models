# Avoiding first-request compilation at new prompt lengths

Compiling a fixed set of lengths at startup cut the average wait at unseen lengths from 3.4 to 4.9 seconds down to 1.17 to 1.37 seconds.

`d07601a` (128-token buckets warmed at startup), `28d3a0b` (whole tiles for short first pieces). The [length probe](https://github.com/Stanley5249/tt-models/blob/08ff477a284073cbc9fa12d06318180c955f3d78/scripts/ttft_lengths.py) sends one-token chat requests at new lengths and times the whole request.

On a fresh `feat/serving` server, eight chat prompts at new lengths took 3.4-4.9 s on average, single requests up to 9.7 s; the same lengths took 1.39 s once built. With buckets: 1.17-1.37 s. 256-row buckets were tried first and cost a 144-token prompt 56 ms of TTFT (238 -> 294 ms), hence whole tiles for first pieces up to 512 tokens.

Two shapes still vary inside a bucket. The KV fill builds per 32-row length, which measured as nothing (0.46, 0.38, 0.39 s for 300, 333 and 365 tokens). The expert chunk count depends on the routing, so a new count builds a program once (about 0.4 s); padding to the worst case would cost every request compute.

Standalone prefill of README text over the milestone (one call, min of 2): 512 tokens 0.514 -> 0.450 s, 2,048 1.581 -> 1.269 s, 8,192 5.618 -> 5.101 s.

We kept two padding rules. `config.prefill_rows` pads to whole tiles for a first piece up to 512 tokens and to multiples of 128 otherwise, and `warmup_model_prefill` builds every length up to the scheduler's chunk size (36 s at 2,048).

[Saved results](2026-11-21-prefill-length-buckets/quality-sampling/): serving runs of `feat/quality-sampling` and `ttft-unseen-lengths.txt`.

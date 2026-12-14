# How much Gemma 4 decode KL varied before BOS

Under the original protocol, repeating a comparison with a different perturbation could move KL by 0.04 to 0.07. The [later protocol](2026-12-05-gemma4-accuracy-protocol.md) added a beginning-of-sequence token and measured about 0.02 KL of spread across three seeds.

`29f6b5a`. `scripts/compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <seed>`: 4 README segments, a 128-token prompt and 128 teacher-forced decode steps each. Seed 0 is plain; seeds 1-2 add 2^-9 relative noise to the embeddings, about one BF16 ulp. Prefill used the same perturbation over 2,048 tokens (`noise_floor.py`, last at `da811f2`).

One possible mechanism is that a near-tie changes which eight experts the router selects. Attention propagates the difference, so a tiny change to the embeddings can affect later tokens as much as a code change.

We used the mean of at least three seeds and treated a difference below about 0.05 KL as inconclusive. [Matched noise](2026-11-21-matched-noise.md) later tied perturbations to the input tokens.

[Saved results](2026-11-17-accuracy-noise-floor/): decode runs at `ea2e6a0` (fp32 post-processing, seeds 0-2), the fused-QKV variants and `prefill2048-noise.jsonl`.

# Check cached decode with the first real Inkling block

The [cached block probe](../../scripts/bench/inkling_checkpoint_cached.py) runs a two-token prefill and two teacher-forced decode steps with token ID 42. It uses [Inkling 2 Mini revision 5703cc2](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) and Transformers 5.25.1. The CPU and TT select the same eight experts at each position. The four positions select 18 distinct experts.

Single-chip Wormhole TTSim runs token attention, paged KV during decode, the static decode convolutions, and the routed experts. The probe runs both expert partitions on the same simulated chip and sums their outputs on CPU. The CPU also runs the projections and router.

| Stage | BFP8 maximum token relative L2 | BFP4 maximum token relative L2 |
| --- | ---: | ---: |
| Prefill | 0.5743% | 8.5600% |
| Decode 1 | 0.5177% | 7.3028% |
| Decode 2 | 0.4495% | 6.6604% |

The maximum absolute hidden error was 0.02856 with BFP8 and 0.53384 with BFP4. BFP4 missed the 4% smoke limit on all three stages.

The original [one-token block probe](2026-12-15-inkling-real-layer.md) still returns the same BFP8 result. The cached run compares the first block's hidden states, not model logits. It does not measure full-checkpoint quality, N300d fit or Pi throughput.

## Reproduce

Use the pinned Pixi environment and single-chip Wormhole TTSim 1.16.0+conda.1. Set `TT_METAL_SIMULATOR` to the simulator library and run from the repository root:

```sh
scratch=$(mktemp -d)
TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1 \
  pixi run python -m scripts.bench.inkling_checkpoint_cached "$scratch"
```

Add `--weight-dtype bfloat4_b` to repeat the comparison with BFP4. That run exits nonzero after reporting all three stages.

The probe reads about 136 MB. It checks the pinned configuration, checkpoint header and hashes for each group of byte ranges. Subsequent runs reuse those bytes. The 4% check is the same first-block smoke limit as the one-token probe.

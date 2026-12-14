# Qwen4 residual injection and launch overhead

On the hybrid server with resident blocks, shared arguments raised single-user decode from 8.64 to 9.77 tok/s on two random requests. Top-token agreement fell from 35/40 to 32/40 in a separate accuracy check.

Checkpoint e45bb9, tt-models baseline 8e625c and shared-argument kernels at 7fd387.

## Why the first fused kernel was slower

The injection kernel reads the projected gate, applies sigmoid, broadcasts the result over the block output and adds each residual stream. The first implementation submitted per-core runtime arguments and took 219 µs in eager dispatch, compared with 136 µs for the existing composition.

Using shared buffer addresses and computing the tile index from the worker coordinates brought the two-token kernel to 92 µs eager and 45 µs in trace replay. The existing composition took 132 and 99 µs respectively in that run. The maximum BF16 element difference was 0.015625 on the synthetic two-token input.

The same launch change applies to the custom convolution and stream reduction. Against the [fused-kernel baseline](2026-12-08-qwen4-fused-kernels.md) at 8e625c, a two-token checkpoint block went from 3.01 to 2.60 ms eager and from 1.92 to 1.82 ms in trace replay.

## Single-request serving and accuracy

| Matched vLLM C1 run | Mean TTFT | Mean TPOT | Decode (1000/TPOT ms) | Aggregate output |
| --- | --: | --: | --: | --: |
| Fused-kernel baseline | 2.84 s | 115.80 ms | 8.64 tok/s | 7.29 tok/s |
| Injection with per-core arguments | 3.00 s | 115.41 ms | 8.67 tok/s | 7.25 tok/s |
| Injection with shared arguments | 3.19 s | 102.34 ms | 9.77 tok/s | 7.91 tok/s |

The server used four Torch threads and one MTP draft and completed both 128-input, 128-output prompts. Draft acceptance was 78.32% with fused injection and 73.47% on the fused-kernel baseline.

Across 40 teacher-forced positions from three short English, Python and Japanese inputs, mean KL against the official BF16 reference changed from 0.0870 to 0.0872 nats. Top-token agreement changed from 35/40 to 32/40. Keep the shared-argument implementation on the opt-in resident path for its serving gain. The spot check covers few positions and shows a change in token choices.

## Attention and recurrent state checks

An isolated [TT-Metal paged decode](https://github.com/tenstorrent/tt-metal/tree/main/ttnn/cpp/ttnn/operations/transformer/sdpa_decode) experiment used the QSA shard geometry of eight query heads and one KV head, each 256 wide, and verified two causal positions at once. With 2,048 positions already cached, BF16 and BFP8 KV replay took 213 and 115 µs respectively. Relative L2 from the FP32 reference was 0.0104 and 0.0131. The timings cover attention only for the dense causal case. They exclude projections, cache writes and sparse selection above 2,051 tokens.

A standalone checkpoint test of QSA layer 3 included packed BFP8 input and output projections, Q/K normalization, 64-dimensional partial RoPE, both paged cache updates, two-token attention, the sigmoid output gate and chip reduction. The initial cache was populated from BF16 prefix activations. At 128 positions, BF16 and BFP8 KV took 402 and 382 µs in trace replay, with relative L2 deviations of 0.0224 and 0.0265. At 2,048 positions, they took 449 and 443 µs, with deviations of 0.0179 and 0.0218. The shorter attention replay from BFP8 accounts for only part of the complete attention path. These runs exercised the dense causal case in isolation.

The TT-Metal recurrence ring matched the functional outputs and both recurrent states bit-for-bit when continuing after either token. It replayed in 387 µs median and 295 µs minimum, compared with 350 and 337 µs for functional recurrence followed by two state slices. Keep the functional cache. The observed minimum alone does not establish a gain.

[Raw measurements](2026-12-08-qwen4-residual-injection/).

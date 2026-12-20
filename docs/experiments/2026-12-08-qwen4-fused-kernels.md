# Qwen4 fused GDN and Gated Residual kernels on N300d

Fusion cut the two-token layer 0 trace from 2.31 to 1.92 ms. Serving still used eager dispatch, where decode rose from 8.46 to 8.64 tok/s on two prompts.

The resident Gated DeltaNet (GDN) blocks use a custom depthwise convolution and SiLU kernel for the packed query, key and value projections. The verification path runs the two tokens through one invocation of TT-Metal's recurrent operator, which returns both intermediate states for draft acceptance and rollback. A second custom kernel multiplies the Gated Residual gates and reduces the four streams in a single pass.

TT-Metal's verification implementation assigns one core per value head. Its development notes identify convolution, gating and tensor preparation as sources of dispatch overhead. [TT-Metal issue #50475](https://github.com/tenstorrent/tt-metal/issues/50475)

## Two-token block timings

Checkpoint e45bb9, tt-models baseline dd6f4b and fused kernels at 8e625c. The checkpoint, expert precision, vocabulary head, host PLE table and tensor parallel placement match the [resident block experiment](2026-12-08-qwen4-device-block.md).

| Two-token device measurement                       | Baseline median | Fused kernels median |
| -------------------------------------------------- | --------------: | -------------------: |
| Layer 0, eager                                     |         3.67 ms |              3.01 ms |
| Layer 0, trace replay                              |         2.31 ms |              1.92 ms |
| GDN including state commit, trace replay           |         0.93 ms |              0.74 ms |
| One Gated Residual mix and injection, trace replay |         0.48 ms |              0.43 ms |
| Layers 4–6, eager                                  |        10.14 ms |              8.66 ms |
| Layers 4–6, trace replay                           |         6.71 ms |              5.82 ms |

[The archived block benchmark](https://github.com/Stanley5249/tt-models/blob/dd6f4b625ceef4f8a7df858b03a9dc48abc4a345/scripts/bench/qwen4_device_block.py) measured synchronized wall time with `--tokens 2`, and `--blocks 3` for layers 4–6. The six-step standalone traces matched their eager outputs bit-for-bit. Relative L2 deviation from the BF16 block changed from 0.0348 to 0.0299 at layer 0 and from 0.1118 to 0.1213 for layers 4–6. The checkpoint test exercised both taking the second state and rejecting the draft, then checked another token from each state against BF16.

The 12-position teacher-forced check matched 11 BF16 top tokens and measured 0.0404 nats mean KL, compared with 11 matches and 0.0434 nats on the baseline. A separate short standalone greedy loop emitted 54 tokens in 5.44 s after four warmup steps.

## How much reached the server

The vLLM C1 benchmark used the same two 128-input, 128-output prompts, greedy sampling, one MTP draft, four Torch threads and Rust frontend as the resident baseline. The CPU governor was `powersave` in both runs.

| vLLM configuration      | Mean TTFT | Mean TPOT | Decode (1000/TPOT ms) | Aggregate output |
| ----------------------- | --------: | --------: | --------------------: | ---------------: |
| Resident baseline       |    3.01 s | 118.19 ms |            8.46 tok/s |       7.10 tok/s |
| Stream mix only         |    3.09 s | 126.41 ms |            7.91 tok/s |       6.68 tok/s |
| Fused kernels at 8e625c |    2.84 s | 115.80 ms |            8.64 tok/s |       7.29 tok/s |

The first combined run measured 8.77 decode tok/s. Draft acceptance changed from 80.85% to 73.47% on the two-prompt sample. Four concurrent greedy completions matched their solo completions. The device gains support keeping the combined kernels on the opt-in resident path. The small C1 sample gives limited evidence about the size of the end-to-end gain.

The Gemma-derived multi-turn benchmark used four clients, four conversations, two turns and the same prompts as the [earlier Qwen4 run](2026-12-08-qwen4-n300d.md). It completed eight requests in 80.4 s, compared with 102.2 s on the earlier hybrid build. Median TTFT went from 20.90 to 20.31 s and mean TPOT went from 1.83 to 1.35 s. The synthetic requests averaged 452 input tokens, with 16 output tokens per turn.

## Why serving kept eager dispatch

The serving replay prototype captured GDN runs with fixed activations and recurrent staging buffers. TTNN's allocation checker stopped the first verification request and reported six live buffers that replay could overwrite. Serving uses eager dispatch. At the measured three-layer replay speed, the 29 resident GDN blocks alone would take about 56 ms for one verification pair. An ideal two accepted tokens per step would allow 13.33 ms for the entire target and MTP at 150 tok/s.

An isolated two-token recurrence benchmark prepacked FP32 inputs and split each 128-wide value head into independent outputs of width 64 or 32. One, two and four splits used 16, 32 and 64 worker cores per chip. Median replay times were 297.7, 272.0 and 339.2 µs, and the unpacked outputs and both recurrent states matched within `1e-6` absolute and `1e-5` relative tolerance. These timings exclude packing cost. The 25.7 µs gain for two splits sets an upper bound on savings from splitting the current operator without further changes.

[Raw measurements](2026-12-08-qwen4-fused-kernels/) and [serving instructions](../serve/qwen4.md).

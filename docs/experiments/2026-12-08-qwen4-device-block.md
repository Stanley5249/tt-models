# Qwen4 decoder block on two Wormhole chips

A two-token Gated DeltaNet (GDN) block took 2.31 ms in one trace. Even if the model accepted both tokens every step, the 30 GDN blocks alone would exceed the 150 tok/s budget.

N300d, checkpoint revision e45bb9, tt-models base 2e888a. Use the BF16 weights from layer 0 with BFP8 projections and BFP4 routed experts. Synthetic input residual streams use seed 34. The block performs both Gated Residual mixes, attention, routing, and the shared and routed experts on device. The stateful trace commits the convolution and FP32 recurrent state to fixed buffers. The two-token path reads the GDN input and output projections once per pair, returns both state versions, and commits the second state for this experiment.

From tt-models `dd6f4b6`, run the [block benchmark](https://github.com/Stanley5249/tt-models/blob/dd6f4b625ceef4f8a7df858b03a9dc48abc4a345/scripts/bench/qwen4_device_block.py) with `snapshot` set to the checkpoint directory.

```sh
pixi run python scripts/bench/qwen4_device_block.py "$snapshot" --tokens 1
pixi run python scripts/bench/qwen4_device_block.py "$snapshot" --tokens 2
pixi run python scripts/bench/qwen4_device_block.py "$snapshot" --tokens 2 --blocks 3
```

## Eager execution and trace replay

Synchronized wall time, excluding host tensor uploads and downloads:

| Device block | Eager median | Trace median |
| --- | --: | --: |
| Original composition, one token and fixed state | 3.55 ms | 2.49 ms |
| Packed projections and fused normalization, one token, advancing state | 2.62 ms | 1.72 ms |
| Packed projections and fused normalization, two tokens, advancing state | 3.67 ms | 2.31 ms |

In the two-token run, separate traces measured 0.93 ms for GDN and state commit, 0.48 ms for one Gated Residual mix and injection, and 0.42 ms for MoE including routing and chip reduction. A full block includes two Gated Residual mixes.

The Gemma DRAM-streaming projection reduced the 8,192-by-256 residual down projection from 160 µs to 126 µs, including layout conversions. For the 256-by-8,192 up projection it took 129 µs versus 49 µs with the regular matmul. The full block kept the regular projection kernels and packed the residual injection into the same down projection. Converting routed experts to short tiles lowered MoE section replay from 418 to 396 µs, but increased eager block time from 3.67 to 3.72 ms. Serving kept tiled experts in resident blocks.

## Agreement with eager and BF16 outputs

Both traces matched the corresponding device eager outputs bit-for-bit across six steps with changing inputs. The mean relative L2 deviation from the BF16 block was 0.0407 for one token and 0.0348 for two tokens. The GDN checkpoint test also accepted the first state of a pair, discarded the second, and checked a different next token against BF16.

A run of three consecutive GDN layers, layers 4 to 6, took 10.14 ms eager and 6.71 ms in one trace for a two-token pair. The trace matched eager bit-for-bit. Its mean relative L2 deviation from BF16 grew to 0.1118 across the three layers on the synthetic inputs.

## What fits in 13.33 ms

At two tokens per step, 150 tok/s allows 13.33 ms for the whole model and drafter. Repeating this 2.31 ms experiment across the 30 GDN blocks alone would take about 69 ms. This is a block-level estimate. It excludes the ten QSA blocks, PLE, the MTP layer, and the vocabulary head. GDN and Gated Residual both need substantially lower latency before composing an end-to-end device trace can approach the target.

## Effect on single-user serving

An attention-only trial kept the 29 eligible recurrent states on device but still transferred every attention output back to the host. Standalone decode changed from 8.35 to 8.53 tok/s and BF16 top-token agreement fell from 11/12 to 9/12. The complete-block variant keeps residuals on device through consecutive GDN layers and returns them to the host at QSA and PLE boundaries. A second standalone comparison measured 8.40 tok/s for the host path and 9.21 tok/s with resident blocks. The 12-position BF16 comparison matched 11 top tokens for both paths and measured KL of 0.0445 and 0.0434 nats respectively.

Two matched vLLM runs used 128 input and 128 output tokens, two prompts, seed zero, four CPU threads, and one MTP draft. Mean TPOT fell from 137.95 to 118.19 ms, equivalent to 7.25 and 8.46 output tok/s for one user. Mean TTFT rose from 2.79 to 3.01 s. Output throughput including prefill rose from 6.30 to 7.10 tok/s. Four concurrent short requests produced the same completions as their solo runs. The device path remains opt-in while its performance coverage is short-context and single-user.

The [raw run results](2026-12-08-qwen4-device-block/) include both serving configurations and the block traces. See the [earlier serving measurements](2026-12-08-qwen4-n300d.md) for the deployed hybrid path.

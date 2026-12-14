# Qwen4 prefill passes

An 8K prompt took about 25 s when decode processed up to 8 tokens at a time (3.2 ms per token). We switched to prefill passes of up to 1024 rows. A cold 8935-token request then took 3766 ms to return its first token.

tt-models 3bb6d1 (passes) and fe04f1 (serving), vllm-tenstorrent 369258, N300d. Each pass gathers the decode layouts of weights and states into plain tensors (`ops/pages.py`), runs chunked SDPA, ttnn's chunked gated delta rule, a causal conv kernel (`ops/conv.py`) and Gemma's routed experts with the shared expert as a ninth route. The last prompt token still runs as a decode step.

## Checking the transition from prefill to decode

Generate fresh references before running the checks. These commands use the example texts at fe04f1. The original long input was not preserved with the measurements, so its exact scores may differ.

    pixi run python scripts/accuracy/qwen4_kl.py reference artifacts/qwen4-kl/short.pt
    pixi run python scripts/accuracy/qwen4_kl.py reference artifacts/qwen4-kl/long.pt --files docs/qwen4.md src/tt_models/models/qwen4/model.py --length 6144 --tail 512
    pixi run python scripts/accuracy/qwen4_kl.py device artifacts/qwen4-kl/short.pt --widths 1 --prefill 0 48 35,50
    pixi run python scripts/accuracy/qwen4_kl.py device artifacts/qwen4-kl/long.pt --widths 1 --prefill 5632 3000,5632

`--prefill 35,50` prefills to 35, then rewinds the last decode step and continues with a pass that starts inside an attention grid row.

Accuracy matches decode steps (mean KL in nats, top-1 agreement):

| Text | Decode only | Prefill | Prefill, two calls |
| --- | --: | --: | --: |
| Short, 137 positions | 0.0268, 97.1% | 0.0305, 97.1% (48) | 0.0313, 97.1% (35,50) |
| Long, 511 positions after 5632 | 0.0377, 93.7% | 0.0403, 94.1% (5632) | 0.0362, 94.1% (3000,5632) |

## Standalone passes with and without fused convolution

Standalone `Qwen4TT.prefill` with three drafts, random tokens, warm programs:

| Tokens | Before the conv kernel | With the conv kernel |
| -----: | ---------------------: | -------------------: |
|    128 |                 218 ms |               191 ms |
|   1024 |    728 ms (1407 tok/s) |  613 ms (1669 tok/s) |
|   4096 |                2942 ms | 2485 ms (1648 tok/s) |

The conv kernel replaced 20 TTNN ops per GDN layer (about 4.8 ms at 1024 rows) with one program of 0.6 ms. For 128 rows, 5,500 TTNN calls took about 200 ms in Python. [Round 8](2026-12-10-qwen4-round-8.md) later showed that host time included waits for the device. A 1024-row pass is device-bound; with per-op syncs, routed experts take 126 ms, all-reduces 81 ms, the hyper-connection mixes about 150 ms and page gathers 50 ms. A 1024-row pass peaks at 121 MiB of DRAM beyond the decode state.

## Cold and warm requests through vLLM

Served with `just serve-qwen4` (three drafts, one streaming chat request at a time with a new cache salt per prompt; prompts are repository source):

| Prompt tokens | Cold TTFT | Warm TTFT |
| ------------: | --------: | --------: |
|           133 |    333 ms |     24 ms |
|          1174 |   1030 ms |     24 ms |
|          4565 |   2537 ms |     25 ms |
|          8935 |   3766 ms |     26 ms |

Decode of a 512-token answer ran at 117 tok/s. Before warmup compiled every pass size, the first prompt of each size paid 1-2 s of program builds.

Gemma's device tests pass and its 1024-token prefill stays at 348 ms after the shared router and layer-sum changes. The 5,000 tok/s and 250 ms cold-TTFT targets need roughly 3x more: candidates are traced passes for short prompts, a fused hyper-connection kernel, and fewer page gathers.

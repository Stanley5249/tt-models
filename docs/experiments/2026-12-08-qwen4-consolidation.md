# Qwen4 consolidation on the device decoder

After [the first traced runs](2026-12-08-qwen4-traced-serving.md), the device decoder became the only Qwen4 path. We made three drafts the default because they were faster on code. One draft gave similar wall time on the agent benchmark and lower p99 inter-token latency (21.8 vs 29.0 ms).

tt-models f4969d8 on `feat/qwen4`, vllm-tenstorrent 369258 on `feat/qwen4`, checkpoint e45bb9, N300d, CPU governor at its default. Servers ran `just serve-qwen4 <drafts>` on port 8123 with a 16K context.

## What the device decoder replaced

The hybrid host model, the eager decoder path and their tests and kernels were removed (831ba2d, 2615903). The standalone `generate` loop and vLLM now share `Qwen4TT.advance`. Net lines added since 58e4c4 in `src/`, `scripts/` and `pyproject.toml`, plus the backend change:

| Revision        | tt-models | vllm-tenstorrent | Total |
| --------------- | --------: | ---------------: | ----: |
| a11baaf, before |     7,237 |              155 | 7,392 |
| 2615903         |     4,868 |              155 | 5,023 |

That is 32% smaller. The KL script added in 24a81a3 adds about 190 lines on top.

## Accuracy across verification widths

`scripts/accuracy/qwen4_kl.py` compares teacher-forced device logits with FP32-compute logits of the BF16 checkpoint, in FP64 over the full vocabulary. With BF16 KV, the four short texts cover 337 positions in total. The long text is 6,144 tokens of repository files, compared at positions 5632-6142 against a BF16-compute reference with QSA.

| Step width | Short KL | Short top-1 | Long KL | Long top-1 |
| ---------: | -------: | ----------: | ------: | ---------: |
|          1 |   0.0696 |       90.5% |  0.0377 |      93.7% |
|          2 |   0.0676 |       89.6% |         |            |
|          4 |   0.0676 |       89.9% |         |            |
|          8 |   0.0675 |       90.5% |  0.0392 |      93.9% |

Width does not change accuracy, so verification at any depth is as accurate as single-token decode. On the same long text, the BF16 reference with dense attention differs from QSA by 0.0122 nats mean KL (max 0.376, top-1 97.3%), well below the quantization error. The device's dense attention is therefore acceptable past 2,051 tokens.

Snapshot restore reproduces a fresh run's greedy tokens exactly, and a snapshot whose tokens the attention cache has overwritten is refused. vLLM streaming returns the same ids as the standalone loop.

## Standalone decode and multi-turn serving

Standalone decode on the code prompt with three drafts: 150.6 tok/s at 3.43 tokens per step; target-only 70.6 tok/s. Through vLLM streaming, four runs gave 148.1, 153.3, 150.4 and 150.3 tok/s, matching the 150 tok/s baseline. A repeated prompt starts in 22 ms (113 ms cold).

Agentic benchmark, `scripts/bench_agentic.py` of vllm-tenstorrent with its defaults: one client, four conversations of eight turns, a 4,096-token system prompt, user messages of 128-1,024 tokens, 128 output tokens, about 8,083 prompt tokens per request on average.

| Drafts | Mean TTFT | Later-turn TTFT | Mean TPOT | ITL p99 |    Wall |
| -----: | --------: | --------------: | --------: | ------: | ------: |
|      3 |    3.24 s |          2.59 s |  10.17 ms | 29.0 ms | 145.4 s |
|      1 |    3.12 s |          2.46 s |   10.9 ms | 21.8 ms | 144.7 s |
|      0 |    2.91 s |          2.27 s |   15.6 ms | 30.7 ms | 156.9 s |

The earlier hybrid runs measured about 7 tok/s on short prompts and [9.77 tok/s with resident blocks](2026-12-08-qwen4-residual-injection.md). Those random requests differ from the standalone code prompt.

The first turn of the first conversation prefills 5.8K tokens in 19-20 s; later conversations restore the 4,096-token snapshot. Prefill runs through 8-row decode steps and dominates the wall time. Skipping readbacks of known prompt chunks (f4969d8) cut it from 3.44 to 3.19 ms per token with three drafts. Drafts slow prefill a little because the MTP layer also runs on prompt chunks.

A device profile at width 8 gives 21.1 ms per target step. A GDN layer takes about 460 us (experts 170, GDN 80, two hyper-connection mixes 50 each, router 47, input projection 34, output projection 30). An attention layer takes about 500 us, including 16 paged cache updates of about 5.8 us each.

## Memory per chip

Each chip has 11,872 MB of usable DRAM. After loading, a 4K context uses 10,843 MB and a 32K context 11,179 MB, which leaves 653 MB after trace capture. A snapshot of the GDN states and PLE history takes 84 MB per chip, so a 32K server with eight snapshots ran out of memory. The recipe now defaults to 16K, and `prepare` allocates snapshots only while more than 200 MB stays free.

## Gemma 4 regression checks

On `feat/qwen4` against origin/main 58e4c4: device tests pass (11), decode latency is unchanged (batch 1 9.66 vs 9.62 ms, batch 16 29.37 vs 29.35 ms), and `compare.py` KL is identical on all 516 positions (0.14983, top-1 85.66%).

The earlier implementations survive under the `archive/qwen4-*` tags.

[2026-12-08-qwen4-consolidation/](2026-12-08-qwen4-consolidation/): KL results (`kl-*.json`), agentic runs (`agentic-*.json`) and Gemma KL before and after (`gemma-kl-*.json`).

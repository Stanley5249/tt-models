# Gemma 4 serving frontend and four-client pauses

**Question.** Can the Python frontend restore forced tool calls while keeping serving performance? Can a smaller prefill budget shorten pauses between streamed tokens at four clients?

**Setup.** N300d, CPU governor `powersave`, Gemma 4 26B-A4B QAT. The shared stack was vllm-tenstorrent 880b05 and vLLM d865a2. The Rust baseline ran on tt-models a23673. The Python runs used tt-models 0f6c0a, which adds the parser and leaves the engine and model code alone.

Start `just serve-gemma4` with `VLLM_USE_RUST_FRONTEND=1` for Rust or `VLLM_USE_RUST_FRONTEND=0` for Python. Both use a 1,024-token step budget for the frontend comparison. Run vllm-tenstorrent's `scripts/bench_agentic.py` in the tt-models Pixi environment with `--clients 1 --conversations 4` and `--clients 4 --conversations 8`, seeds 0, 1 and 2, after a discarded warmup. Time to first token (TTFT) and time per output token (TPOT) are client measurements. Throughput divides output tokens by benchmark wall time, including client startup. Generated text is fed into subsequent turns, so request lengths can differ.

**Tool calls.** `serve_check.py tools` passed all 10 cases on Python. The cases cover automatic calls and prose, required and named calls with thinking on and off, and streamed required and named calls. The parser uses the same Gemma structural tag as [the old plugin](2026-11-21-tool-choice.md).

**Frontend comparison.** Means of three runs. Each four-client run recorded 8,128 gaps.

| Frontend | Clients | TTFT (ms) | TPOT (ms) | Output tokens/s | Gaps over 100 ms |
| -------- | ------: | --------: | --------: | --------------: | ---------------: |
| Rust     |       1 |       649 |      10.9 |            60.4 |                0 |
| Python   |       1 |       662 |      10.9 |            60.0 |                0 |
| Rust     |       4 |       888 |      21.6 |           135.0 |             85.3 |
| Python   |       4 |     1,190 |      19.4 |           134.3 |             40.3 |

At four clients, mean TTFT per run ranged from 828 to 923 ms on Rust and from 1,070 to 1,372 ms on Python. Gaps over 100 ms ranged from 61 to 128 on Rust and from 37 to 42 on Python. The three Python runs started after the three Rust runs, so the comparison does not isolate order effects.

**Frontend decision.** The default is Python. It enforces required and named calls, keeps throughput at both tested loads and has fewer long gaps at four clients. Four-client requests took about 300 ms longer to start streaming. Rust remains available through the same serving recipe.

**Prefill profile.** Run the Python frontend with `GEMMA4_TIMING=1` and `--max-num-batched-tokens` set to 1,024 or 512, then use the same four-client benchmark with seeds 0 and 1. With 512 tokens, the largest measured prefill in a mixed prefill and decode step took 440 ms, down from 743 ms with 1,024. Mixed steps increased from 160 to 312 across both runs. The step logs show how prefill delays decode work in a mixed step. They do not identify the server step behind each client gap. The instrumented 1,024-token runs had lower throughput than their logging-free counterparts, so the budget comparison below uses logging-free runs.

| Prefill budget | TTFT (ms) | TPOT (ms) | Output tokens/s | Gaps over 100 ms | Gaps over 300 ms |
| -------------- | --------: | --------: | --------------: | ---------------: | ---------------: |
| 1,024 tokens   |     1,221 |      19.4 |           133.1 |             39.5 |             30.5 |
| 512 tokens     |     1,252 |      28.8 |           100.8 |            364.5 |             76.0 |

**Budget decision.** Keep 1,024 tokens. In the two runs with matching seeds, 512 tokens lowered throughput by 24% and made pauses more frequent despite shorter individual prefill steps. The runs used the workstation's existing `powersave` governor, so the result applies to this workload and machine setup.

**Data.** [Per-run metrics and step counts](2026-12-05-gemma4-serving-frontend/results.json). Raw client results and server logs are in the serving checkout's `artifacts/frontend/`.

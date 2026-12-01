# Serving Gemma 4 26B-A4B on an N300

How the vLLM backend works, what it supports, and how to check a change. Measurements and the reasons behind each design live in [experiments](experiments/README.md); this guide links to them instead of repeating their numbers. The current design is the [2026-11-29 integration](experiments/2026-11-29-gemma4-integration.md).

    just serve-gemma4                                # 127.0.0.1:8000, model "gemma4"
    pixi run python scripts/serve/serve_check.py     # request lifecycle checks

## Architecture

The adapter is `src/tt_models/models/gemma4/vllm_adapter.py`. `src/tt_models/vllm_plugin.py`, a `vllm.general_plugins` entry point, registers it and the tool parser in every vLLM process. The model (`model.py`, `attention.py`, `moe.py`) runs on a 1x2 mesh with tensor parallelism over the two chips; its decode programs are generic ops in `ops/` with kernels in `ops/kernels/`.

### KV cache

vLLM owns every layer's KV cache ([hybrid KV cache](experiments/2026-11-21-hybrid-kv-cache.md)). Sliding layers are `SlidingWindowSpec` and global layers `FullAttentionSpec`; vLLM's hybrid manager forms 5 sliding groups and 1 global group with their own page tables, and the i-th layer of every group shares one K and one V buffer (`kv_cache.py`). With `--block-size 64` the sliding groups use 64-token blocks and the global group 128-token blocks, so every view holds the same bytes per block. Every layer reads and writes at absolute positions through its group's page table. The model keeps no per-request state, so preemption, resumption, prefix hits and batch-row moves need no adapter hooks. Sliding groups index their page tables by absolute position, also after vLLM frees the blocks behind the window, so the model refuses a pool with fewer blocks than `--max-model-len` / 64. `GEMMA4_KV_POOL_GIB` sets the pool size per chip (2.0 by default: the weights take 9.1 of 11.87 GiB, and prefill passes need about 0.5 GiB).

### Prefill

`Gemma4TT.prefill_many(pieces)` computes every piece's positions `[start, len(tokens))` and writes only their K/V. `start` must lie on the block grid, the lcm of the group block sizes (128), so prefix hits and chunk ends never rewrite shared blocks; the adapter refuses a chunk alignment off the grid at startup. The pieces of a scheduler step share passes of at most 1,024 rows (`PASS_TOKENS`); a piece pads to 64 rows, or to one tile when it is short and alone, and a longer piece continues in later passes on the block grid. Each pass's projections, MLP and experts read their weights once for all its rows; the experts compute only the tokens that selected them (`ops/routed_experts.py`). Every piece writes its K/V before any piece of the pass attends, and every piece attends through the paged cache with one-tile query chunks, so a token gets the same bits whether its prefix came from the cache, an earlier chunk or the same pass, and whatever else the pass holds. Padding rows go to vLLM's null block 0, which no page table maps a live position to. The adapter warms the programs of every padded length at startup.

Prefix caching is vLLM's automatic prefix caching. Chunked prefill uses the plugin's scheduler with one decode step after every prefill chunk ([decode interleave](experiments/2026-11-21-decode-interleave.md)); `--max-num-batched-tokens 1024` makes a scheduler step one pass.

### Decode

A decode step runs as one trace per batch size (1, 2, 4, 8, 16 rows, the next one up holding fewer active rows) and kind of step (greedy, sampled, full logits). Every chip holds half of the columns of the token embedding, and the step's first program sends each chip's half to the other one. The weights stream from DRAM through programs that keep their inputs, outputs and the exchange of partial sums between the chips in L1 (`ops/dram_linear.py`, `ops/feed_forward.py`, `ops/exchange.py`); a step's tiles are one tile row as high as the batch. A second sub-device on the two spare columns prefetches the attention and MLP weights while the experts leave DRAM idle (`ops/prefetch.py`), and the workers sit next to the DRAM banks they read, placed per chip by NoC link load (`ops/placement.py`, `ops/routes.py`). The experts program computes the union of the experts the rows selected, so an expert several rows picked is read once. Attention uses ttnn's paged update and paged SDPA decode, with a fixed number of cores per head up to 4 rows.

The step writes its tokens and the next positions back into its own inputs, so consecutive steps need no host input. The adapter declares the plugin's async decode (contract 1): it reloads inputs only when the batch changes, copies page tables only when a group's table changed, and reads the tokens one step behind. Every intermediate of a trace stays in L1, so a program built after a capture cannot overwrite trace memory; prefill switches the sub-device manager off and the next decode step switches it back on.

Steps of 8 or more rows split attention over the cores differently from smaller steps, so their bits differ from smaller steps by rounding, and a greedy request can continue differently at a near-tie when it shares decode steps with others. Within one batch size the other rows never change a row's bits (`tests/test_device.py`).

### Sampling

A greedy step reads no logits: each worker keeps the maxima of its columns, every tie goes to the lowest token ID, and the chips' winners merge in vocabulary order, so the token is the exact argmax of the full FP32 logits ([integration](experiments/2026-11-29-gemma4-integration.md)). A sampled step keeps every chip's 64 largest logits per row and draws on the device with temperature, top-k <= 64 and top-p over the soft-capped logits; the random number is a hash of the seed and the position, so a seeded request draws the same alone and among others. At equal logits on the top-k border the device keeps the lowest token IDs, where vLLM keeps all of them. Requests without a seed get a random one.

The plugin decides per step: logprobs, penalties, top-k above 64, structured output or other host-only options make the whole step read full logits for vLLM's host sampler. Prefill returns full logits, and vLLM samples the first token on the host.

### Tool choice

`src/tt_models/models/gemma4/tool_parser.py` registers xgrammar's `gemma_4` structural tag, so `tool_choice="required"` and named tools are enforced ([tool choice](experiments/2026-11-21-tool-choice.md)). It needs the xgrammar override in `pyproject.toml`.

### Precision

Experts are BFP4 at LoFi; attention, MLP, LM head and KV cache are BFP8; the decode residual stream and its norms stay FP32 inside the programs (`config.Precision`). The checkpoint is Q4_0, which BFP4 cannot hold ([weight formats](experiments/2026-11-17-weight-precision.md), [BFP4](experiments/2026-11-21-bfp4-mixed-precision.md)). The weight prefetcher streams BFP8 tiles only, so other attention or MLP precisions run without it.

## Capabilities

| Capability | Status |
| --- | --- |
| Continuous batching | Up to 16 concurrent requests (`--max-num-seqs`); 32 is not enabled ([integration](experiments/2026-11-29-gemma4-integration.md)) |
| Prefix caching | Supported, block-grid hit granularity |
| Chunked prefill with decode interleave | Supported |
| Preemption and resumption | Supported (`serve_check.py preempt`) |
| Streaming, stop sequences, EOS, cancellation | Supported |
| Greedy, temperature, top-k <= 64, top-p, seed | On the device |
| Penalties, larger top-k, logprobs, structured output | vLLM's host sampler (per-step fallback) |
| Tool calls, reasoning parser | Through vLLM (gemma4 parsers) |
| `tool_choice="required"` or a named tool | Enforced by `tool_parser.py` |
| Async decode | Supported (plugin contract 1) |
| Embeddings, `prompt_logprobs` | No (generative model; the plugin refuses prompt logprobs) |
| `sample_on_device_mode: all` | No: prefill returns logits |
| vLLM streaming-input sessions | No: they resume prefill off the block grid |
| Multimodal, speculative decoding, data parallel | No (no MTP heads in this checkpoint) |

## Checking a change

Run what the change can affect, from the repository root, with no other job on the card. `py` stands for `pixi run python`.

| What | Command |
| --- | --- |
| Format, lint, types | `just check` |
| Host logic | `just test` |
| Device paths, random weights | `just test -m device` |
| Greedy step against full-logit argmax | `py scripts/accuracy/greedy_check.py --steps 100` |
| Decode accuracy against fp32 | `py scripts/accuracy/compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <k>` for k = 0..2 |
| Standalone speed | `py scripts/bench/decode.py --batches 1 4 16 --steps 100 [--kind sample]`, `py scripts/bench/prefill.py` |
| Decode stalls | `py scripts/bench/stress.py --rows 16 --waves 200` |
| Serving lifecycle | `py scripts/serve/serve_check.py` against a running server |
| Preemption | `GEMMA4_KV_POOL_GIB=0.2 just serve-gemma4 --max-model-len 4096`, then `py scripts/serve/serve_check.py preempt` |
| Serving speed | `py scripts/serve/bench_tis.py <label> c1-128-128-n8 c16-128-128-n64-sampled c1-2048-128-n4 c16-1024-256-n32-sampled` |

Accuracy needs 3 seeds and speed a baseline run ([experiments](experiments/README.md)). A change that keeps the numerics leaves `compare.py`'s metrics identical.

## Profiling

    pixi run tt-scope tracy scripts/profile/workload.py --programs 20000 -- --batch 4 --decode-steps 2 --trace
    pixi run tt-scope report "artifacts/runs/$RUN"                                              # RUN: the capture's folder name
    pixi run python scripts/profile/trace_breakdown.py "artifacts/runs/$RUN" --phase decode1

`trace_breakdown.py` recomputes op time and gaps from device firmware cycles, because tt-scope's op-to-op latency is host time under trace replay ([tt-scope findings](experiments/2026-11-19-tt-scope-findings.md)). Other tools: `scripts/profile/memory_report.py` (per-chip DRAM), `scripts/bench/soak.py` (DRAM growth over many traced steps), server logs with `GEMMA4_TIMING=1` (per-call prefill time), and `kill -USR1` on the engine process, which prints the stacks of its threads.

## Open work

- **Single-user decode.** The layers are latency-bound, not DRAM-bound, and the full head cannot be pruned exactly; running the dense MLP inside the expert program is the largest saving left ([decode profile](experiments/2026-12-01-gemma4-decode-profile.md)).
- **32 users.** The programs support 32-row steps, but the experiment they come from saw an intermittent device stall at 32 rows whose cause is not found ([integration](experiments/2026-11-29-gemma4-integration.md)).
- **KV pool.** The device embedding and the separate prefill copies of the attention and MLP weights leave 2.0 GiB per chip to the KV cache, against 2.5 before the integration.
- **Prefill.** The all-reduces are bound by one Ethernet link.
- **Tool choice upstream.** Drop `tool_parser.py` once vLLM sets the structural tag for gemma4 (vllm-project/vllm#53363).
- **Quality.** The served build scores 25/40 on GPQA Diamond, 7/10 on upstream's subset; comparing precision choices needs more questions or seeds ([accuracy at `1017069`](experiments/2026-12-01-gemma4-accuracy.md)).

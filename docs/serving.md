# Serving Gemma 4 26B-A4B on an N300

The server reads the [original BF16 checkpoint](experiments/2026-12-05-gemma4-weight-sources.md) from the local Hugging Face cache. [Download it before starting](../README.md#quick-start).

Use the default Python frontend for required or named tool calls. The pinned Rust frontend rejects `--tool-parser-plugin`. For Rust, set `VLLM_USE_RUST_FRONTEND=1` and run `vllm serve` without that flag or its path. Compare the [frontend measurements](experiments/2026-12-05-gemma4-serving-frontend.md) and [backend migration](experiments/2026-12-05-vllm-tenstorrent-backend.md).

    just serve-gemma4                                     # 127.0.0.1:8000, model "gemma4"
    pixi run pytest -m "server and not small_pool" -s     # run in a second terminal

See [capabilities](#capabilities) for supported requests, [checking a change](#checking-a-change) for the baseline comparison and [profiling](#profiling) for trace capture.

## Stopping the server

For a manual run, identify the Python `vllm serve` process under your `just serve-gemma4` or `just serve-qwen4` launch. Use `ps -u "$USER" -o pid,ppid,tty,args --forest` to verify the process tree and model. If you cannot distinguish your server from another run, stop here.

Send `kill -TERM <pid>` to that Python process. Stopping only the launcher or the optional Rust listener can leave `EngineCore` holding the N300. The server aborts its requests and gives `EngineCore` up to `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS`, 120 s by default, to close the mesh. Wait that long, then verify that the server's workers have exited and the port and card are free.

Ctrl-C in the launch terminal signals every process in the group at once, so `EngineCore` may exit before it closes the mesh. The card stays usable afterwards. Use SIGTERM when you need the close.

## Architecture

[vllm-tenstorrent](https://github.com/Stanley5249/vllm-tenstorrent) runs the scheduler's steps through the [Gemma 4 adapter](../src/tt_models/models/gemma4/tenstorrent.py). The [entry point](../pyproject.toml) maps `Gemma4ForConditionalGeneration` to this adapter under `vllm_tenstorrent.models`.

The [integrated model](experiments/2026-11-29-gemma4-integration.md) splits work across two chips in a 1x2 mesh. Model-specific code lives in [model.py, attention.py and moe.py](../src/tt_models/models/gemma4/). Paths starting with `ops/` below refer to the [shared operations and kernels](../src/tt_models/common/ops/).

### KV cache

Keep request state in vLLM's KV blocks. A request can move to a different batch row or resume after preemption, so a row cannot own state. The [hybrid cache check](experiments/2026-11-21-hybrid-kv-cache.md) forced preemption and compared the resumed outputs with solo runs.

Keep token positions absolute even after vLLM frees blocks behind a sliding window. The [cache implementation](../src/tt_models/models/gemma4/kv_cache.py) gives each group its own page table. Layers at the same index in different groups share a key buffer and a value buffer.

| Layer type | vLLM specification  | Groups | Tokens per block with `--block-size 64` |
| ---------- | ------------------- | -----: | --------------------------------------: |
| Sliding    | `SlidingWindowSpec` |      5 |                                      64 |
| Global     | `FullAttentionSpec` |      1 |                                     128 |

Both layouts use the same bytes per block. The pool needs at least `--max-model-len / 64` blocks to cover all positions. Set `kv_pool_gib` under `--additional-config.tenstorrent` to change the default 2.0 GiB per chip. At integration the weights used 9.1 of 11.87 GiB per chip. Prefill needs about 0.5 GiB.

### Prefill

The [hybrid cache](experiments/2026-11-21-hybrid-kv-cache.md) aligns prefix hits to 128 tokens, the least common multiple of the two block sizes. The scheduler also ends every non-final chunk on that grid. This protects shared prefix blocks from rewrites.

1. `Gemma4TT.prefill_many(pieces)` processes positions `[start, len(tokens))` for each piece. If a caller supplies an unaligned start, the model recomputes from the previous boundary and rewrites only that request's positions with identical values.
2. A pass holds up to 1,024 rows (`PASS_TOKENS`). Each piece pads to 64 rows, or one tile for a short piece running alone. Longer pieces continue on the block grid. Warmup compiles every padded length.
3. The projections, MLP and experts share weight reads across the pass. [Routed experts](../src/tt_models/common/ops/routed_experts.py) process only the tokens that selected them.
4. Every piece writes its keys and values before attention starts. Padding writes to vLLM's null block 0. No live position maps to it. Attention reads through the paged cache in one-tile query chunks, so a token sees the same bits whether its prefix came from this pass, an earlier pass or a cache hit.

With automatic prefix caching, vLLM schedules prompt chunks and running decodes together. The model runs prefill first, then one [decode step](experiments/2026-11-21-decode-interleave.md). The recipe caps each step at 1,024 tokens with `--max-num-batched-tokens`. Many short prompts can still require more than one pass because of padding.

### Decode

The model captures separate traces for greedy, sampled and full-logit steps at 1, 2, 4, 8 and 16 rows. It rounds the active count up to the next supported size. The first program exchanges the two halves of the token embedding between chips.

The [linear](../src/tt_models/common/ops/dram_linear.py), [feed-forward](../src/tt_models/common/ops/feed_forward.py) and [exchange](../src/tt_models/common/ops/exchange.py) programs stream weights from DRAM. Inputs, outputs and partial sums stay in L1. Each tile has one row per batch slot.

A second sub-device on two spare columns [prefetches weights](../src/tt_models/common/ops/prefetch.py) for attention and the MLP when the experts leave DRAM idle. The model places workers near their banks based on each chip's NoC link load (`ops/placement.py`, `ops/routes.py`). Rows that choose the same expert [share its weight read](experiments/2026-11-23-shared-expert-reads.md). Attention uses TTNN's paged update and paged SDPA decode with a fixed number of cores per head up to four rows.

The device writes tokens and positions back into the next step's inputs. vLLM schedules that step before reading the tokens. The adapter marks the affected rows pending. If the rows, positions and step kind match, the model replays the trace and copies only changed page tables. Otherwise the host waits for the tokens it needs and reloads the inputs.

The host reads tokens one step behind. Trace intermediates stay in L1, so programs built later cannot overwrite trace memory. Prefill switches off the sub-device manager and the next decode switches it back on.

Steps with at least eight rows split attention across cores differently. Rounding can change a greedy choice at a near-tie when the batch size changes. At fixed batch size, the [device tests](../tests/test_device.py) check that other rows leave a row's bits unchanged.

### Sampling

For greedy decoding, the host reads only the winners. Each worker keeps the maxima of its columns, every tie goes to the lowest token ID, and the chips' winners merge in vocabulary order, so the token is the exact argmax of the full FP32 logits ([integration](experiments/2026-11-29-gemma4-integration.md)).

A sampled step keeps every chip's 64 largest logits per row and draws on the device with temperature, top-k <= 64 and top-p over the soft-capped logits; the random number is a hash of the seed and the position, so a seeded request draws the same alone and among others. At equal logits on the top-k border the device keeps the lowest token IDs, where vLLM keeps all of them. Requests without a seed get a random one.

The host samples the first token from prefill logits. During decode, logprobs, penalties, min-p, min-tokens, top-k above 64 and structured output also need the host sampler. Even one such request makes the step read full logits for every row.

### Tool choice

On the Python frontend, `tool_parser.py` replaces vLLM's `gemma4` parser with one that adds xgrammar's `gemma_4` structural tag, so required and named tool calls are enforced. Without the plugin, as on the Rust frontend, the built-in `gemma4` parser supports automatic tool choice only ([vLLM #53363](https://github.com/vllm-project/vllm/issues/53363)). Use `pixi run pytest -m server -k tools` to verify forced calls over the Python frontend.

### Precision

Experts use BFP4 at LoFi. Attention, the MLP, the LM head and the KV cache use BFP8. The decode residual stream and its norms stay FP32 inside the programs (`config.Precision`).

The default checkpoint is Google's original BF16 one, which stays closer to the original model under this packing than the Q4_0 QAT checkpoint or Xylolabs' BFP4 GPTQ export ([checkpoint comparison](experiments/2026-12-05-gemma4-weight-sources.md), [weight formats](experiments/2026-11-17-weight-precision.md), [BFP4](experiments/2026-11-21-bfp4-mixed-precision.md)). The weight prefetcher streams BFP8 tiles only, so other attention or MLP precisions run without it.

`just serve-gemma4 <checkpoint>` serves another checkpoint with the same tensor names, from a HF repo ID or a local snapshot directory, with its own weight cache. The QAT-derived Xylolabs export preserved its BFP grid during packing, but the accuracy checks showed no gain ([Xylolabs BFP4](experiments/2026-12-05-xylolabs-bfp4.md)).

## Capabilities

| Capability | Status |
| --- | --- |
| Continuous batching | Up to 16 concurrent requests (`--max-num-seqs`); 32 is not enabled ([integration](experiments/2026-11-29-gemma4-integration.md)) |
| Prefix caching | Supported, block-grid hit granularity |
| Chunked prefill with decode interleave | Supported |
| Preemption and resumption | Supported (`test_preempt` in the [serve checks](../tests/serve/test_serve.py)) |
| Streaming, stop sequences, EOS, cancellation | Supported |
| Greedy, temperature, top-k <= 64, top-p, seed | On the device |
| Penalties, larger top-k, logprobs, structured output | vllm-tenstorrent's host sampler (per request) |
| Automatic tool calls and reasoning | Both frontends |
| `tool_choice="required"` or a named tool | [Python frontend](#tool-choice) |
| Async scheduling | Supported |
| Embeddings, `prompt_logprobs`, `bad_words` | No |
| Device sampling of the first token | No: prefill returns logits |
| vLLM streaming-input sessions | No: they resume prefill off the block grid |
| Multimodal, speculative decoding, data parallel | No (no MTP heads in this checkpoint) |

## Checking a change

Gemma 4 accuracy scripts use the QAT checkpoint for input text and the default reference. Device tests use random weights but still read its `config.json`.

```sh
pixi run hf download google/gemma-4-26B-A4B-it-qat-q4_0-unquantized
```

Run the suite from the repository root with no other job on the card. It runs the teacher-forced KL against the fp32 reference, standalone decode timing and tokens, then starts the server, runs the lifecycle checks and stops it, in about 2 minutes. Create the `main` worktree once. Compare fresh baseline and candidate output directories ([validation record](experiments/2026-12-13-validation-suite.md)).

    git worktree add .agents/worktrees/baseline main
    pixi run python scripts/suite.py quick artifacts/suite/main-gemma --model gemma4 --src .agents/worktrees/baseline
    pixi run python scripts/suite.py quick artifacts/suite/candidate-gemma --model gemma4 --baseline artifacts/suite/main-gemma

A change that keeps the numerics repeats every KL row and decoded token, which the comparison reports under `same_logits`. Other checks, where `py` stands for `pixi run python`:

| What | Command |
| --- | --- |
| Device paths, random weights | `pixi run pytest -m device` |
| Greedy step against full-logit argmax | `py scripts/accuracy/greedy_check.py --steps 100` |
| Decode accuracy against fp32, three seeds | `py scripts/accuracy/compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <k>` for k = 0..2 |
| Standalone speed | `py scripts/bench/decode.py --batches 1 4 16 --steps 100 [--kind sample]`, `py scripts/bench/prefill.py` |
| Preemption | `just serve-gemma4 google/gemma-4-26B-A4B-it --max-model-len 4096 --additional-config.tenstorrent.kv_pool_gib 0.2`, then `pixi run pytest -m small_pool` |
| Forced tool calls | `pixi run pytest -m server -k tools` against the Python frontend |

Accuracy changes need [three seeds](experiments/README.md#compare-measurements).

## Profiling

Set `LAUNCHER` to wrap either server inside the Pixi environment. For example, `LAUNCHER="/usr/bin/time -v" just serve-gemma4` reports resource use when the server exits. Leave it unset for a normal run.

The models name their parts for the [flight recorder](https://github.com/Stanley5249/tt-metal/blob/feat/flight-recorder-fork/fork/maintenance.md#flight-recorder) of our tt-metal fork. The recorder stores every replay and host event of a running server and a random sample of its ops, at under 1% of its speed. It needs a TTNN build with the recorder, which the pinned wheel does not have yet. Without it the names cost nothing.

Set `TT_METAL_FLIGHT_RECORDER` to a directory before starting the server or a benchmark. Each process that opens the card writes files of bounded size to a folder there, named by its process id. [`scope`](../src/tt_models/common/timeline.py) marks the decoder layers and the head. Wrap new model code in a scope when you need its ops under their own name.

Use [`agents.py`](../scripts/serve/agents.py) to load the server as several Pi agents do:

    pixi run python scripts/serve/agents.py --model gemma4 --agents 4 --turns 12 --events "$TT_METAL_FLIGHT_RECORDER"

`--events` adds each agent's turns and tool waits to the same timeline. Two runs with the same options send the same load, so you can compare their totals. For one decode step without a server, record [`decode.py`](../scripts/bench/decode.py).

For a running server, set `timing` in `--additional-config.tenstorrent` to log host time for prefill and decode submission. The decode timer stops when the host submits the work. Use the device trace for execution time.

## Open work

- **Single-user decode.** The [profile](experiments/2026-12-01-gemma4-decode-profile.md) found no cheap way to prune the full head while preserving exact greedy output. The prefetcher is ahead of the ops, so it is not the limit. [Starting the expert reads during the MLP](experiments/2026-12-16-gemma4-early-reads.md) helps four and eight users but not one, because the MLP's exchange slows down beside the reads. Untested ideas are to run the router inside the program of the O projection and to join the MLP with the expert program. The measurements bound their gain at about 1 ms per step.
- **32 users.** The programs support 32-row steps, but the experiment they come from saw an intermittent device stall at 32 rows whose cause is not found ([integration](experiments/2026-11-29-gemma4-integration.md)).
- **KV pool.** The device embedding and the separate prefill copies of the attention and MLP weights leave 2.0 GiB per chip to the KV cache, against 2.5 before the integration.
- **Prefill.** The all-reduces run over one Ethernet link at about 5 GB/s; neither tested kernel change sped them up ([prefill reduce](experiments/2026-12-05-gemma4-prefill-reduce.md)). Prefill now holds the whole dense MLP on each chip, which drops one of the three reductions and makes a 1,024-token pass 4.7% faster ([MLP replica](experiments/2026-12-05-gemma4-prefill-mlp-replica.md)).
- **Pauses while others prefill.** In the four-client agentic benchmark, streams pause for up to 0.5-0.8 s while other requests prefill. There `--long-prefill-token-threshold 256` shortened the worst pauses by about 23% for 8.5% less throughput; the recipe does not use it ([mixed steps](experiments/2026-12-05-gemma4-mixed-steps.md)).
- **Quality.** These are historical QAT results. For the current BF16 model, see the [checkpoint comparison](experiments/2026-12-05-gemma4-weight-sources.md). Before the HiFi3 change, the QAT build scored 128/198 (64.6%) on GPQA Diamond, 25/40 on the first 40 and 7/10 on upstream's subset ([Xylolabs BFP4](experiments/2026-12-05-xylolabs-bfp4.md), [accuracy at `1017069`](experiments/2026-12-01-gemma4-accuracy.md)). With BOS, the QAT build scored KL 0.152 against its own FP32 reference. Against fp32 with its own weight rounding it scores about what BF16 arithmetic does, and in a weight-only ablation exact experts bring the rounded model from 0.158 to 0.038, but serving them needs new Q4_0 kernels for decode and prefill ([accuracy protocol](experiments/2026-12-05-gemma4-accuracy-protocol.md)).

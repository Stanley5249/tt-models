# Serving Gemma 4 26B-A4B on an N300

The server reads the [original BF16 checkpoint](experiments/2026-12-05-gemma4-weight-sources.md) from the local Hugging Face cache. [Download it before starting](../README.md#quick-start).

The [Gemma 4 integration](experiments/2026-11-29-gemma4-integration.md) runs on [vllm-tenstorrent](https://github.com/Stanley5249/vllm-tenstorrent). Use the Python frontend for `just serve-gemma4`. The pinned Rust frontend rejects `--tool-parser-plugin`. To use Rust, set `VLLM_USE_RUST_FRONTEND=1` and run `vllm serve` without the plugin flag and its path. See the [frontend comparison](experiments/2026-12-05-gemma4-serving-frontend.md) and the [backend comparison](experiments/2026-12-05-vllm-tenstorrent-backend.md) for measurements.

    just serve-gemma4                                # 127.0.0.1:8000, model "gemma4"
    pixi run python scripts/serve/serve_check.py     # run in a second terminal

## Stopping the server

For a manual run, identify the Python `vllm serve` process under your `just serve-gemma4` or `just serve-qwen4` launch. Use `ps -u "$USER" -o pid,ppid,tty,args --forest` to verify the process tree and model. If you cannot distinguish your server from another run, stop here.

Send `kill -TERM <pid>` to that Python process. Stopping only the launcher or the optional Rust listener can leave `EngineCore` holding the N300. Allow the configured `--shutdown-timeout` for cleanup, then verify that the server's workers have exited and the port and card are free.

## Architecture

vllm-tenstorrent, a vLLM platform plugin, runs the scheduler's steps through `src/tt_models/models/gemma4/tenstorrent.py`, which `pyproject.toml` registers for `Gemma4ForConditionalGeneration` under the `vllm_tenstorrent.models` entry point. The model (`model.py`, `attention.py`, `moe.py`) runs on a 1x2 mesh with tensor parallelism over the two chips. Its decode programs are generic ops in `ops/` with kernels in `ops/kernels/`.

### KV cache

Keep request state in vLLM's KV blocks. A request can move to a different batch row or resume after preemption, so a row cannot own state. The [hybrid cache check](experiments/2026-11-21-hybrid-kv-cache.md) forced preemption and compared the resumed outputs with solo runs.

Use absolute token positions even after vLLM frees blocks behind a sliding window. Sliding layers are `SlidingWindowSpec` and global layers `FullAttentionSpec`; vLLM's hybrid manager forms 5 sliding groups and 1 global group with their own page tables, and the i-th layer of every group shares one K and one V buffer (`kv_cache.py`). With `--block-size 64` the sliding groups use 64-token blocks and the global group 128-token blocks, so every view holds the same bytes per block. Each layer uses its group's page table. To cover every absolute position, the model refuses a pool with fewer blocks than `--max-model-len` / 64. The `kv_pool_gib` key of `--additional-config.tenstorrent` sets the pool size per chip (2.0 by default: the weights take 9.1 of 11.87 GiB, and prefill passes need about 0.5 GiB).

### Prefill

`Gemma4TT.prefill_many(pieces)` computes every piece's positions `[start, len(tokens))` and writes only their K/V. `start` must lie on the block grid, the lcm of the group block sizes (128), so prefix hits never rewrite shared blocks. vLLM's prefix hits are on that grid; vllm-tenstorrent's scheduler ends chunks on that grid too. A start off the grid, which no current scheduling produces, recomputes back to the grid and writes this request's own positions with the same bits. The pieces of a scheduler step share passes of at most 1,024 rows (`PASS_TOKENS`); a piece pads to 64 rows, or to one tile when it is short and alone, and a longer piece continues in later passes on the block grid. Each pass's projections, MLP and experts read their weights once for all its rows; the experts compute only the tokens that selected them (`ops/routed_experts.py`). Every piece writes its K/V before any piece of the pass attends, and every piece attends through the paged cache with one-tile query chunks, so a token gets the same bits whether its prefix came from the cache, an earlier chunk or the same pass, and whatever else the pass holds. Padding rows go to vLLM's null block 0, which no page table maps a live position to. Warmup builds the programs of every padded length.

Prefix caching is vLLM's automatic prefix caching. vLLM's scheduler puts every running decode and prefill chunks in a step, which runs the chunks as prefill passes and then the decodes as one decode step, so decodes never wait more than one chunk ([decode interleave](experiments/2026-11-21-decode-interleave.md)). `--max-num-batched-tokens 1024` caps a step's prefill at 1024 tokens, one pass unless many short prompts pad past it, and vllm-tenstorrent's scheduler ends every chunk but a prompt's last on the grid.

### Decode

A decode step runs as one trace per batch size (1, 2, 4, 8, 16 rows, the next one up holding fewer active rows) and kind of step (greedy, sampled, full logits). Every chip holds half of the columns of the token embedding, and the step's first program sends each chip's half to the other one. The weights stream from DRAM through programs that keep their inputs, outputs and the exchange of partial sums between the chips in L1 (`ops/dram_linear.py`, `ops/feed_forward.py`, `ops/exchange.py`); a step's tiles are one tile row as high as the batch. A second sub-device on the two spare columns prefetches the attention and MLP weights while the experts leave DRAM idle (`ops/prefetch.py`), and the workers sit next to the DRAM banks they read, placed per chip by NoC link load (`ops/placement.py`, `ops/routes.py`). The experts program computes the union of the experts the rows selected, so an expert several rows picked is read once. Attention uses ttnn's paged update and paged SDPA decode, with a fixed number of cores per head up to 4 rows.

The step writes its tokens and the next positions back into its own inputs, so consecutive steps need no host input. vLLM schedules the next step before it reads this one's tokens; vllm-tenstorrent marks those rows pending, and the model replays the trace when the rows, positions and kind of step are the same, copying only the page tables that changed. Otherwise it reloads the inputs from the host, waiting for the tokens it needs. The host reads the tokens one step behind. Every intermediate of a trace stays in L1, so a program built after a capture cannot overwrite trace memory; prefill switches the sub-device manager off and the next decode step switches it back on.

Steps of 8 or more rows split attention over the cores differently from smaller steps, so their bits differ from smaller steps by rounding, and a greedy request can continue differently at a near-tie when it shares decode steps with others. Within one batch size the other rows never change a row's bits (`tests/test_device.py`).

### Sampling

A greedy step reads no logits: each worker keeps the maxima of its columns, every tie goes to the lowest token ID, and the chips' winners merge in vocabulary order, so the token is the exact argmax of the full FP32 logits ([integration](experiments/2026-11-29-gemma4-integration.md)). A sampled step keeps every chip's 64 largest logits per row and draws on the device with temperature, top-k <= 64 and top-p over the soft-capped logits; the random number is a hash of the seed and the position, so a seeded request draws the same alone and among others. At equal logits on the top-k border the device keeps the lowest token IDs, where vLLM keeps all of them. Requests without a seed get a random one.

vllm-tenstorrent decides per request: logprobs, penalties, min-p, min-tokens, top-k above 64, structured output or other host-only options sample the request on the host, and a decode step that holds such a request reads full logits for every row. Prefill returns full logits, and the host samples the first token.

### Tool choice

On the Python frontend, `tool_parser.py` replaces vLLM's `gemma4` parser with one that adds xgrammar's `gemma_4` structural tag, so required and named tool calls are enforced. Without the plugin, as on the Rust frontend, the built-in `gemma4` parser supports automatic tool choice only (vllm-project/vllm#53363). Use `pixi run python scripts/serve/serve_check.py tools` to verify forced calls over the Python frontend.

### Precision

Experts are BFP4 at LoFi; attention, MLP, LM head and KV cache are BFP8; the decode residual stream and its norms stay FP32 inside the programs (`config.Precision`). The default checkpoint is Google's original BF16 one, which stays closer to the original model under this packing than the Q4_0 QAT checkpoint or Xylolabs' BFP4 GPTQ export ([checkpoint comparison](experiments/2026-12-05-gemma4-weight-sources.md), [weight formats](experiments/2026-11-17-weight-precision.md), [BFP4](experiments/2026-11-21-bfp4-mixed-precision.md)). The weight prefetcher streams BFP8 tiles only, so other attention or MLP precisions run without it.

`just serve-gemma4 <checkpoint>` serves another checkpoint with the same tensor names, from a HF repo ID or a local snapshot directory, with its own weight cache. Xylolabs' BFP4 GPTQ checkpoint runs at the default precision without loss but is not more accurate ([Xylolabs BFP4](experiments/2026-12-05-xylolabs-bfp4.md)).

## Capabilities

| Capability | Status |
| --- | --- |
| Continuous batching | Up to 16 concurrent requests (`--max-num-seqs`); 32 is not enabled ([integration](experiments/2026-11-29-gemma4-integration.md)) |
| Prefix caching | Supported, block-grid hit granularity |
| Chunked prefill with decode interleave | Supported |
| Preemption and resumption | Supported (`serve_check.py preempt`) |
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

Run the suite from the repository root with no other job on the card. It runs the teacher-forced KL against the fp32 reference, standalone decode timing and tokens, then starts the server, runs the lifecycle checks and stops it, in about 2 minutes. Give it a baseline run of `main` to compare with ([validation record](experiments/2026-12-13-validation-suite.md)).

    git worktree add .agents/worktrees/baseline main
    pixi run python scripts/suite.py quick artifacts/suite/main-gemma --model gemma4 --src .agents/worktrees/baseline
    pixi run python scripts/suite.py quick artifacts/suite/<label> --model gemma4 --baseline artifacts/suite/main-gemma

A change that keeps the numerics repeats every KL row and decoded token, which the comparison reports under `same_logits`. Other checks, where `py` stands for `pixi run python`:

| What | Command |
| --- | --- |
| Device paths, random weights | `just test -m device` |
| Greedy step against full-logit argmax | `py scripts/accuracy/greedy_check.py --steps 100` |
| Decode accuracy against fp32, three seeds | `py scripts/accuracy/compare.py --decode-steps 128 --offsets 0 1024 2048 3072 --trace --perturb <k>` for k = 0..2 |
| Standalone speed | `py scripts/bench/decode.py --batches 1 4 16 --steps 100 [--kind sample]`, `py scripts/bench/prefill.py` |
| Preemption | `just serve-gemma4 google/gemma-4-26B-A4B-it --max-model-len 4096 --additional-config.tenstorrent.kv_pool_gib 0.2`, then `py scripts/serve/serve_check.py preempt` |
| Forced tool calls | `py scripts/serve/serve_check.py tools` against the Python frontend |

Accuracy changes need [three seeds](experiments/README.md#compare-measurements).

## Profiling

Set `LAUNCHER` to wrap either server inside the Pixi environment. For example, `LAUNCHER="/usr/bin/time -v" just serve-gemma4` reports resource use when the server exits. Leave it unset for a normal run.

Run the [profiling workload](../scripts/profile/workload.py) under a Tracy collector that supports TT-Metal device events. For example, use these workload arguments for a batch of four:

    pixi run python scripts/profile/workload.py --batch 4 --decode-steps 2 --trace

The command runs the workload on the card. The collector must record the trace and export the operations report separately. Save the CSV with its phase signposts as `artifacts/runs/$RUN/report/ops_perf_results.csv`, then run:

    pixi run python scripts/profile/trace_breakdown.py "artifacts/runs/$RUN" --phase decode1

Use [`trace_breakdown.py`](../scripts/profile/trace_breakdown.py) with `--layer-ops` to group operations by decoder layer. The script computes gaps from firmware cycles because the first operation's [reported latency](glossary.md#what-the-profiler-sees) can include the wait before replay.

For a running server, set `timing` in `--additional-config.tenstorrent` to log host time for prefill and decode submission. The decode timer stops when the host submits the work. Use the device trace for execution time.

## Open work

- **Single-user decode.** The layers are latency-bound, not DRAM-bound, and the full head cannot be pruned exactly; running the dense MLP inside the expert program is the largest saving left ([decode profile](experiments/2026-12-01-gemma4-decode-profile.md)).
- **32 users.** The programs support 32-row steps, but the experiment they come from saw an intermittent device stall at 32 rows whose cause is not found ([integration](experiments/2026-11-29-gemma4-integration.md)).
- **KV pool.** The device embedding and the separate prefill copies of the attention and MLP weights leave 2.0 GiB per chip to the KV cache, against 2.5 before the integration.
- **Prefill.** The all-reduces run over one Ethernet link at about 5 GB/s; neither tested kernel change sped them up ([prefill reduce](experiments/2026-12-05-gemma4-prefill-reduce.md)). Prefill now holds the whole dense MLP on each chip, which drops one of the three reductions and makes a 1,024-token pass 4.7% faster ([MLP replica](experiments/2026-12-05-gemma4-prefill-mlp-replica.md)).
- **Pauses while others prefill.** In the four-client agentic benchmark, streams pause for up to 0.5-0.8 s while other requests prefill. There `--long-prefill-token-threshold 256` shortened the worst pauses by about 23% for 8.5% less throughput; the recipe does not use it ([mixed steps](experiments/2026-12-05-gemma4-mixed-steps.md)).
- **Quality.** Before the HiFi3 change, the served build with Google's checkpoint scored 128/198 (64.6%) on GPQA Diamond, 25/40 on the first 40 and 7/10 on upstream's subset ([Xylolabs BFP4](experiments/2026-12-05-xylolabs-bfp4.md), [accuracy at `1017069`](experiments/2026-12-01-gemma4-accuracy.md)). With BOS in the protocol, the device scores KL 0.152 against fp32. Against fp32 with its own weight rounding it scores about what BF16 arithmetic does, and in a weight-only ablation exact experts bring the rounded model from 0.158 to 0.038, but serving them needs new Q4_0 kernels for decode and prefill ([accuracy protocol](experiments/2026-12-05-gemma4-accuracy-protocol.md)).

# Serving Qwen4-35B-A3B on an N300d

Follow the [quick start](../../README.md#quick-start) to download the pinned checkpoint. Choose one server command.

    just serve-qwen4      # 4 requests at once, each with a context of up to 160K
    just serve-qwen4 1 8  # 1 draft, 8 requests at once with up to 64K each
    just serve-qwen4 0    # target only, any sampling option

The first start packs weights into `~/.cache/tt-models/qwen4/` and takes a few minutes. Later starts take about a minute. [Stop the server](README.md#stopping-the-server) before switching configurations.

## Choose a context length and draft count

The [recipe](../../justfile) takes the number of draft tokens first and the number of concurrent requests (`seqs`) second. Each request needs one row for its last token and one per draft. The [decoder](../../src/tt_models/models/qwen4/tenstorrent.py) allows at most 16 rows, so `seqs * (drafts + 1) <= 16`.

| Concurrent requests | Draft counts that fit | Context limit per request |
| ------------------: | --------------------- | ------------------------: |
|              1 or 2 | 0, 1, 3, 7            |                      192K |
|         4 (default) | 0, 1, 3 (default)     |                      160K |
|                   8 | 0, 1                  |                       64K |

Four requests share about 167K tokens of KV cache. One can use 160K only if the others leave enough room. vLLM preempts requests when the cache fills. With one lane the cache holds about 203K tokens. The model reserves 90 MiB per chip for prefill, whose measured peak was 64 MiB regardless of context length.

In the [long-context tests](../experiments/2026-12-11-qwen4-round-9.md#how-much-of-a-long-prompt-the-model-recalled), Qwen4 recalled 47 of 48 facts and solved five of six chains at 168K. At 190K it missed every chain in one of four documents. At 256K it missed at least one chain in both documents.

For a single 256K request, store values in BFP4 and keys in BFP8. The recipe inserts extra arguments unquoted, so supply the checkpoint and revision and quote the JSON twice.

    just serve-qwen4 3 1 Qwen/Qwen4-35B-A3B e45bb9529f2e6c3f4c2c91984926a3e1619f296d \
        --max-model-len 262144 --additional-config "'{\"tenstorrent\":{\"kv_dtype\":\"bfp8/bfp4\"}}'"

## Run a coding agent

Run `pi --agent-dir scripts/serve/pi --model tt-vllm/qwen4` as described in [Run a coding agent](../../README.md#run-a-coding-agent). The [Pi provider](../../scripts/serve/pi/models.json) sets `contextWindow` to the recipe's default `--max-model-len` of 163840 for four sequences, so change it when you choose [another context length](#choose-a-context-length-and-draft-count). The server parses reasoning and automatic tool calls. See [limits](#limits) for streamed requests that require a tool call.

Pi sends its thinking level as the chat template's `reasoning_effort`. The [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) accepts `off`, `low`, `high` and `xhigh`, so the provider hides Pi's `minimal`, `medium` and `max`. With thinking off, the provider uses the card's non-thinking temperature 0.7 and top-p 0.8. It leaves out the card's presence penalty of 1.5 because penalties need full logits, as described below.

With [multi-token prediction (MTP)](#mtp), the model samples greedy and top-k requests up to k = 64. The checkpoint defaults to temperature 1, top-k 20 and top-p 0.95. Logprobs, penalties, structured output and larger top-k values require separate steps that send full logits to [vLLM's sampler](../experiments/2026-12-09-qwen4-serving-round-3.md). With zero drafts, the backend samples every token from the model's logits.

The recipe uses [1024-token chunks](../experiments/2026-12-10-qwen4-round-8.md#why-we-halved-the-chunk-size) so other requests can decode after each prefill pass. It sets `--no-async-scheduling` because the host gap was already about 0.3 ms. [Async scheduling](../experiments/2026-12-09-qwen4-agent-serving-round-2.md) delayed the first token by one step.

To measure the workload, replay a captured Pi session against the running server. Each request continues the preceding conversation.

    pixi run python scripts/serve/replay.py scripts/serve/sessions/pi-fix-bug.jsonl.gz

## Checking a change

[Stop any manual server](README.md#stopping-the-server). Generate only the missing [reference logits](../../scripts/accuracy/qwen4_kl.py). The short reference covers four texts. The long reference stores the final 512 positions of a 6144-token input. The check scores 511 because the last token has no successor.

    pixi run python scripts/accuracy/qwen4_kl.py reference ~/.cache/tt-models/qwen4-kl/short.pt
    pixi run python scripts/accuracy/qwen4_kl.py reference ~/.cache/tt-models/qwen4-kl/long.pt \
        --files scripts/accuracy/qwen4-prompt.txt src/tt_models/models/qwen4/model.py --length 6144 --tail 512

The long input includes this guide. To compare with [the recorded KL](../experiments/2026-12-13-validation-suite.md#the-kl-gate), use the original cached `long.pt`. Regenerating it from the revised guide changes the text. Reuse the same files for the baseline and candidate. If you regenerate a reference after either input changes, rerun the baseline.

Run the [suite](../experiments/2026-12-13-validation-suite.md) with exclusive access to the N300. It manages its own server. Create the baseline worktree once and run the following commands from the project root.

    git worktree add .agents/worktrees/baseline main
    pixi run python scripts/suite.py quick /tmp/tt-models/suite/main --src .agents/worktrees/baseline
    pixi run python scripts/suite.py quick /tmp/tt-models/suite/candidate --baseline /tmp/tt-models/suite/main

Use a fresh output directory for each run. The suite keeps the baseline logits. After a successful comparison it removes candidate files that match the baseline byte for byte. Pass `--keep-logits` if you plan to use that candidate as a baseline.

| Tier | Approximate time | Coverage |
| --- | --: | --- |
| `quick` | 4 to 5 min | Teacher-forced KL on the four short texts, request lifecycle and one Pi fix-bug replay |
| `long` | 7 min | `quick`, the KL inputs of `full`, a 32K prompt next to a stream and retrieval at 161K |
| `full` | 26 min | KL on the short texts at widths 1, 2, 4 and 8 and on the 6K text at width 4, lifecycle, quality, three alternating replays of both Pi sessions, a 32K prompt next to a stream and retrieval at 161K |

The quality check uses three seeds. It covers 48 facts and six variable chains in 32K and 112K excerpts of a novel, MATH-500 level 5 with thinking, coding and tool calls.

The suite flags higher KL against the BF16 checkpoint, lower top-1 agreement, a quality score down by more than one item or a replay slowdown above 3% (2% for full-run medians). A numerically unchanged build repeats the device logits exactly, so KL between the two device runs is zero.

## Architecture

`src/tt_models/models/qwen4/tenstorrent.py` implements vllm-tenstorrent's model interface for `Qwen4MoeForConditionalGeneration`. It drives the engine:

| File                      | Owns                                                            |
| ------------------------- | --------------------------------------------------------------- |
| `engine.py`               | Running target steps, verifying drafts and making the next ones |
| `model.py`                | Weights, KV caches, traces and prefill passes                   |
| `steps.py`                | The inputs of steps and prefill passes, which the host writes   |
| `lanes.py`                | Each sequence's tokens, GDN and PLE states, and their snapshots |
| `layers.py`, `drafter.py` | The decoder layer and the MTP layer                             |

### Decoder

A step processes 1, 2, 4 or 8 positions per lane. Gated DeltaNet (GDN) reads each lane's state separately. Other programs see a single tile of rows.

Each of the 40 layers mixes the four residual streams into the block input (`ops/hyper.py`), runs the GDN (`linear_attention.py`, `ops/gdn.py`) or attention block (`attention.py`), mixes again and runs the MoE block (`moe.py`). Layer 1 also adds the PLE block's n-gram features (`ple_block.py`), whose rows the host looks up (`ple.py`) while layer 0 runs.

The streams stay replicated on both chips; the blocks split their heads and experts over the chips and exchange partial sums. The layers after the PLE layer run next to the shared weight prefetcher in `tt_models/common/ops/`. A step is three traces, and the host writes the next step's inputs while one runs.

The GDN cache keeps the recurrent state before the last step and what each of its tokens adds, so the next step commits the accepted rows first and a rejected draft costs nothing to undo.

### MTP

The MTP layer proposes a draft using the target's residual streams and the next token. It uses its own streams for later drafts. Prefill also runs this layer so its KV cache covers the prompt.

The target verifies the last token and its drafts together. The model commits rows up to the first rejected draft. Each row returns the 64 largest logits.

- Greedy decoding accepts a draft if it matches the target's highest-scoring token.
- For sampling, the draft comes from the drafter's top-64 distribution q. Given target distribution p, the model accepts it with probability `min(1, p/q)`. On rejection it samples from the normalized residual `max(0, p - q)`. This preserves the target distribution ([sampling code](../../src/tt_models/common/speculation.py)).
- For host verification, the target keeps its final mix in DRAM and returns full logits. vLLM verifies the drafts. `finish_speculative` commits the tokens and starts the next drafts with the drafter's argmax.

[Verification widths](../experiments/2026-12-08-qwen4-consolidation.md) gave similar accuracy. Different rounding at near-ties can still change greedy text.

### Sequence state and prefix reuse

Each lane holds one request's GDN states and PLE history, 56 MB per chip. The attention caches are vLLM's paged KV blocks, so vLLM's prefix cache tells the model how many tokens of a request are already computed. Running requests keep lanes 0 to n - 1, because a step costs as much as its highest lane. A new request takes the lane whose sequence it continues, as the next turn of a conversation does. Otherwise the model copies the longest state that the request starts with from another lane or a snapshot, or starts over.

A KV hit alone cannot restore GDN state or PLE history. vLLM can recycle a slot immediately, so [check the entire committed prefix](../../src/tt_models/models/qwen4/tenstorrent.py) before reusing a lane. Only the new tokens need conversion to a Python list.

The scheduler asks `reusable_prefix` how much of a hit the model can continue, and counts only that much as computed. It then schedules the rest as ordinary prompt chunks of at most `--max-num-batched-tokens` tokens, and other requests decode between them. The recomputed chunks write new KV blocks, so a repeated prompt can hold some of its blocks twice. `vllm:prefix_cache_hits_total` counts only the tokens that the model did not recompute.

The prefix cache stores whole 64-token blocks. Each lane saves its state at the last boundary it crossed. The first `device_marks` lanes (default 1) use device slots if enough DRAM remains after allocating a minimal KV cache. Saving a boundary on the host instead stalls the device for about 20 ms per 64 tokens.

The model also saves state before the last token of the four most recent prompts and at positions 1024, 2048, 4096 and so on. These [snapshots](../experiments/2026-12-09-qwen4-agent-serving-round-2.md) help when a conversation changes or two requests share a system prompt. A host snapshot takes about 1 ms to save in command-queue order with reused buffers and 9 ms to restore. In `additional_config.tenstorrent`, `host_snapshots` defaults to 8 and `snapshots` adds device slots (default 0). When these are full, a new prompt end replaces the oldest one. If there is none, it replaces the deepest snapshot. A few new prompts can therefore remove the deep states of an older document, and its next hit recomputes more.

### Attention

The [QSA indexer](../../src/tt_models/models/qwen4/attention.py) keeps 512 groups of four tokens plus the last partial group. Attention is dense through 2051 tokens. Beyond that, each query selects which full groups to keep.

- Decode scores groups up to the current position in one program (`ops/qsa.py`). Each row gathers the keys and values of its selected groups.
- Prefill scores the groups from the indexer cache. One RISC-V per row selects the top groups above a sampled bound. The [attention kernel](../experiments/2026-12-12-qwen4-round-10.md) splits heads across two cores per tile row. It reads the union of selected key tiles from the paged caches and masks each row to its own groups.

### Precision

Routed experts are BFP4. Projections, the LM head and the MTP layer's dense weights are BFP8. The KV cache is BFP8 (`kv_dtype`, one type or K's and V's, such as "bfp8/bfp4"), the MTP layer's KV cache BFP4 (`draft_kv_dtype`), the QSA indexer keys BFP8 (`idx_dtype`), and the GDN states FP32. A token takes 6086 bytes of cache per chip, or 4822 with BFP4 values ([record](../experiments/2026-12-11-qwen4-round-9.md)). The MTP draft head uses a BFP4 copy of the first 65,536 rows of the LM head.

### Request isolation

Compare a batched request with its solo run up to the first differing token. The [check](../../tests/serve/test_serve.py) accepts that token only if it ranks in the solo top five and falls less than 2 nats below the best. It stops there.

Changing step width moved the margin between the top two tokens by up to 2.4 nats on the KL texts. In the [validation runs](../experiments/2026-12-13-validation-suite.md#isolation), the first differing tokens scored 0.09 to 0.46 nats below the solo best.

A prefix hit repeats the bits of a cold run if the same cuts between prefill passes produced its state and KV blocks. This holds for a repeated prompt on an idle server, and [`test_recompute`](../../tests/serve/test_serve.py) checks it. The next turn of a conversation can differ, because it reads KV blocks that the last turn computed with other cuts and in decode steps. So can a cold prompt next to a stream, because decode rows leave room for chunks of only 960 tokens. The [record](../experiments/2026-12-23-qwen4-prefix-recompute.md#when-a-hit-repeats-the-cold-output) has the measurements.

### Prefill program reuse

Pass the token offset at runtime. Using the offset as a program attribute compiled new kernels at each position. Their binaries stayed in DRAM for the life of the server. A [long retrieval test](../experiments/2026-12-11-qwen4-round-9.md) ran out of memory after earlier requests had left those binaries in memory. Check reuse across different offsets on the same server.

## Limits

### Decode speed

- At 3K context, [one lane took 25.0 ms per step](../experiments/2026-12-09-qwen4-round-5.md). In the [earlier breakdown](../experiments/2026-12-09-qwen4-decode-bounds.md), the target graph took 19.7 ms on the device at four rows. The three drafts took 4.70 ms on the host clock, falling to 4.03 ms after round 4.
- One request decodes at about 100 tok/s in coding-agent sessions: a step keeps about 3 of 4 tokens and takes 29 to 32 ms from 4K to 40K tokens of context ([record](../experiments/2026-12-09-qwen4-agentic-serving.md)). The target step of 4 rows alone takes 19.5 to 22 ms on the device ([record](../experiments/2026-12-09-qwen4-agent-serving-round-2.md)).
- Routed experts read their weights at the DRAM limit, so busy lanes share about 250 tok/s at most ([record](../experiments/2026-12-08-qwen4-batched-decode.md)).

### Prompt length and concurrent requests

- Prefill runs one lane at a time. During a 32K prefill, another stream advanced about 1.4 steps/s in [round 8](../experiments/2026-12-10-qwen4-round-8.md) and 2.06 steps/s in [round 11](../experiments/2026-12-12-qwen4-round-11.md).
- Prefill of real text takes about 21 s for 32K, 86 s for 112K and 235 s for 256K (BFP4 V), in 1024-row passes. A pass at 8K spends 180 ms of its 587 ms of device time in the routed experts, 137 ms in the hyper-connection mixes and 133 ms in the GDN blocks, and the sums over both chips take about 70 ms ([record](../experiments/2026-12-12-qwen4-round-11.md)). The passes are bound by device time, not by the host: tracing them saved 0 to 7% ([record](../experiments/2026-12-10-qwen4-round-8.md)).
- A prefill pass of up to 128 tokens costs about 195 ms, of which its layers outside attention take 130 ms on the device ([record](../experiments/2026-12-10-qwen4-round-8.md)). An agent turn of up to 1024 new tokens runs one pass ([record](../experiments/2026-12-09-qwen4-round-6.md)).

- At 190K, prefill took about 160 s. One-lane decode took 25.9 ms per step at 4K and 30.2 ms at 190K ([round 10](../experiments/2026-12-12-qwen4-round-10.md), [round 11](../experiments/2026-12-12-qwen4-round-11.md)). With BFP4 values at width 4, [round 9](../experiments/2026-12-11-qwen4-round-9.md) measured KL of 0.0414 to 0.0514 instead of 0.0357 against the CPU reference at 6K. At 64K the reference was a device run with BF16 KV. KL rose from 0.0738 to 0.1159.

### Sampling and tool calls

- Requests that need vLLM's sampler decode more slowly under MTP, about 107 tok/s for greedy with logprobs, because each step reads full logits.
- The streamed `tool_choice: "required"` request returns the tool call as text: vLLM's streaming front end gives it no grammar and does not parse it.

Follow the [Qwen4 optimization rounds](../experiments/README.md#qwen4-optimization-rounds) to trace how these limits changed.

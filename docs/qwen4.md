# Serving Qwen4-35B-A3B on an N300d

Run `pixi install --locked`. Download the original BF16 checkpoint, then start the server, which listens on 127.0.0.1:8000:

    pixi run hf download Qwen/Qwen4-35B-A3B --revision e45bb9529f2e6c3f4c2c91984926a3e1619f296d
    just serve-qwen4      # 4 requests at once, each with a context of up to 160K
    just serve-qwen4 1 8  # 1 draft, 8 requests at once with up to 64K each
    just serve-qwen4 0    # target only, any sampling option

The recipe arguments are the MTP drafts (3 by default) and the requests served at once (`seqs`, 4 by default). Up to four requests share a KV cache of about 167K tokens, and each may use up to 160K of it, so one long agent session and a few shorter requests run on the same server; vLLM preempts a request when the cache runs out. One or two requests get up to 192K each, eight up to 64K. The cache leaves 90 MiB per chip for a prefill pass, whose peak, 64 MiB, does not grow with the context. One request gets up to 256K with BFP4 values (`kv_dtype` "bfp8/bfp4") at a small cost in accuracy. `just` pastes extra arguments into the command unquoted, so pass the checkpoint arguments too and quote the JSON twice ([record](experiments/2026-12-11-qwen4-round-9.md)):

    just serve-qwen4 3 1 Qwen/Qwen4-35B-A3B e45bb9529f2e6c3f4c2c91984926a3e1619f296d \
        --max-model-len 262144 --additional-config "'{\"tenstorrent\":{\"kv_dtype\":\"bfp8/bfp4\"}}'"

Recall over the whole context holds at 168K as in round 8; at 190K one of four documents lost its five-step chains, and at 256K two of two lost some. For Pi, set the model's `contextWindow` to the server's `--max-model-len` and `maxTokens` to 32768. Pass `--max-model-len` to change it. A step holds at most 16 rows, so `seqs` times drafts plus one must not exceed 16. The server parses Qwen4's tool calls and reasoning, so agents such as Pi work against it. With MTP, the model samples greedy requests and those with top-k up to 64 itself (the checkpoint's defaults are temperature 1, top-k 20 and top-p 0.95). Requests with logprobs, penalties, structured output or a larger top-k run in steps of their own, whose full logits go to vLLM's sampler, so every sampling option works ([record](experiments/2026-12-09-qwen4-serving-round-3.md)). With 0 drafts, the backend samples every token from the model's logits. The recipe hands prompts to the model in chunks of 1024 tokens (`--max-num-batched-tokens`), so the other requests decode after every prefill pass ([record](experiments/2026-12-10-qwen4-round-8.md)). The recipe passes `--no-async-scheduling`: MTP works under async scheduling, but the host time between steps is already about 0.3 ms, so async only delays the first token by one step ([record](experiments/2026-12-09-qwen4-agent-serving-round-2.md)). The first start packs the weights into `cache/qwen4/`, which takes a few minutes. Later starts take about a minute.

To measure an agent workload, replay a captured Pi session; each request continues the conversation the server holds, as the agent's would:

    pixi run python scripts/serve/replay.py scripts/serve/sessions/pi-fix-bug.jsonl.gz

Generate missing reference logits once with the [KL script](../scripts/accuracy/qwen4_kl.py). Use `cache/qwen4-kl/short.pt` for the four short texts and `cache/qwen4-kl/long.pt` for the 6K text. Use the same references for both runs.

To check a change, run the suite with the N300 free. It starts and stops the server itself ([record](experiments/2026-12-13-validation-suite.md)):

    git worktree add .agents/worktrees/baseline main
    pixi run python scripts/suite.py quick artifacts/suite/main --src .agents/worktrees/baseline
    pixi run python scripts/suite.py quick artifacts/suite/<label> --baseline artifacts/suite/main

Use a fresh output directory for each run. The suite keeps the baseline logits. After a successful comparison it removes candidate files that match the baseline byte for byte. Pass `--keep-logits` if you plan to use that candidate as a baseline.

`quick` takes about 2.5 minutes: the teacher-forced KL of four short texts against the BF16 checkpoint, the request lifecycle checks and one replay of the Pi fix-bug session. `full` takes about 26 minutes: KL at every step width and on a 6K text, quality with three seeds (48 facts and 6 variable chains in 32K and 112K of a novel, MATH-500 level 5 with thinking, coding, tool calls), three alternating replays of both Pi sessions, a 32K prompt next to a decoding stream and a 161K retrieval. The comparison flags higher KL, lower top-1, replays more than 3% slower (2% for the medians of `full`) and quality scores more than one item lower. The device is deterministic, so a change that keeps the numerics shows a KL of 0 between the two runs' device logits.

## Architecture

`src/tt_models/models/qwen4/tenstorrent.py` implements vllm-tenstorrent's model interface for `Qwen4MoeForConditionalGeneration`. It drives the device decoder in `model.py`.

### Decoder

A step runs 1, 2, 4 or 8 consecutive tokens of each of 1, 2, 4 or 8 requests (lanes) as rows: the other programs see one tile of rows, and the GDN program reads each lane's state. Each of the 40 layers mixes the four residual streams into the block input (`ops/hyper.py`), runs the Gated DeltaNet (`linear_attention.py`, `ops/gdn.py`) or attention block (`attention.py`), mixes again and runs the MoE block (`moe.py`). Layer 1 also adds the PLE block's n-gram features (`ple_block.py`), whose rows the host looks up (`ple.py`) while layer 0 runs. The streams stay replicated on both chips; the blocks split their heads and experts over the chips and exchange partial sums. The layers after the PLE layer run next to the shared weight prefetcher in `tt_models/common/ops/`. A step is three traces, and the host writes the next step's inputs while one runs.

Short greedy requests can diverge between solo and batched runs, because steps of different widths round differently. Changing the width moves a token's logprob by up to 2.4 nats on the KL texts. Every solo-batched divergence measured so far picked a token at most 0.26 nats below the solo best, so the isolation check accepts a divergence at a token in the solo top 5 and less than 2 nats below the best ([record](experiments/2026-12-13-validation-suite.md)).

The GDN cache keeps the recurrent state before the last step and what each of its tokens adds, so the next step commits the accepted rows first and a rejected draft costs nothing to undo.

### MTP

The MTP layer drafts the token after the next from the target's residual streams and the next token, then chains further drafts from its own streams. A step verifies the last token and its drafts as rows and commits the rows up to the first rejected draft. Prompt chunks also run the MTP layer, so its KV cache covers the prompt. The target head returns each row's 64 largest logits. A greedy request drafts the drafter's argmax and accepts the drafts that are the target's argmax. A sampled request draws each draft from the drafter's top-64 distribution q, accepts it with probability min(1, p/q) and draws a rejected position from the residual max(0, p - q), so speculation does not change the sampling distribution (`sampling.py`). A request that needs vLLM's sampler runs in a step of its own: the target graph keeps a DRAM copy of its final mix, the head writes that step's full logits, vLLM verifies the drafts, and `finish_speculative` commits the tokens and drafts the next ones by the drafter's argmax. Steps of different widths round differently, so greedy text can differ from target-only decoding at near-ties. Accuracy is the same at every width ([record](experiments/2026-12-08-qwen4-consolidation.md)).

### Sequence state and prefix reuse

Each lane holds one request's GDN states and PLE history, 56 MB per chip. The attention caches are vLLM's paged KV blocks, so vLLM's prefix cache tells the model how many tokens of a request are already computed. Running requests keep lanes 0 to n - 1, because a step costs as much as its highest lane. A new request takes the lane whose sequence it continues, as the next turn of a conversation does. Otherwise the model restores the longest snapshot that the request starts with, or starts over.

The model compares the scheduler’s committed prefix with the lane’s int32 token history before reusing state. A slot number alone cannot identify a request because vLLM can recycle it immediately. A normal verification step converts only the new tokens to a Python list.

The prefix cache holds whole blocks of 64 tokens, so each lane also keeps its state at the last block boundary it crossed: in a device slot for the first `device_marks` lanes (1 by default) if the DRAM left after a minimal KV cache holds one, else in host memory, which stalls the device for about 20 ms per 64 tokens. The model also saves snapshots before the last token of the four latest prompts and at prompt positions 1024, 2048, 4096 and so on, so a conversation whose history changes, or that shares a system prompt with another, reuses most of it. Snapshots live in host memory (`host_snapshots` in `additional_config.tenstorrent`, 8 by default), so the KV cache gets the DRAM. A host snapshot costs about 1 ms to save, because it reads in command-queue order into reused buffers, and 9 ms to restore. `snapshots` adds device slots, 0 by default ([record](experiments/2026-12-09-qwen4-agent-serving-round-2.md)).

### Attention

QSA keeps the top 2048 tokens of a context in groups of four. Up to 2051 tokens attention is dense. Past that, a decode step scores the groups up to the context with a fused program (`ops/qsa.py`), selects each row's top 512 groups, gathers their K and V, and attends to those. A prefill pass scores each row's groups from the indexer cache in one program, selects each row's top 512 groups on one RISC-V per row from the keys above a sampled bound, and attends per tile row of the pass, its heads split over two cores, to the union of the key tiles its rows selected, read in place from the paged caches, with a mask of each row's own groups ([record](experiments/2026-12-12-qwen4-round-10.md)).

### Precision

Routed experts are BFP4. Projections, the LM head and the MTP layer's dense weights are BFP8. The KV cache is BFP8 (`kv_dtype`, one type or K's and V's, such as "bfp8/bfp4"), the MTP layer's KV cache BFP4 (`draft_kv_dtype`), the QSA indexer keys BFP8 (`idx_dtype`), and the GDN states FP32. A token takes 6086 bytes of cache per chip, or 4822 with BFP4 values ([record](experiments/2026-12-11-qwen4-round-9.md)). The MTP draft head uses a BFP4 copy of the first 65,536 rows of the LM head.

## Limits

- A decode step of one lane at 3K takes 25.0 ms: the target graph about 19 ms on the device, mostly chains of small programs and the experts' DRAM reads, and the drafts 4 ms ([bounds](experiments/2026-12-09-qwen4-decode-bounds.md), [round 5](experiments/2026-12-09-qwen4-round-5.md)).
- One request decodes at about 100 tok/s in coding-agent sessions: a step keeps about 3 of 4 tokens and takes 29 to 32 ms from 4K to 40K tokens of context ([record](experiments/2026-12-09-qwen4-agentic-serving.md)). The target step of 4 rows alone takes 19.5 to 22 ms on the device ([record](experiments/2026-12-09-qwen4-agent-serving-round-2.md)).
- Routed experts read their weights at the DRAM limit, so busy lanes share about 250 tok/s at most ([record](experiments/2026-12-08-qwen4-batched-decode.md)).
- Prefill passes run one lane at a time and stall the other lanes' decode: while a 32K prompt prefills, another request advances about 1.4 steps per second ([record](experiments/2026-12-10-qwen4-round-8.md)).
- Prefill of real text takes about 21 s for 32K, 86 s for 112K and 235 s for 256K (BFP4 V), in 1024-row passes. A pass at 8K spends 180 ms of its 587 ms of device time in the routed experts, 137 ms in the hyper-connection mixes and 133 ms in the GDN blocks, and the sums over both chips take about 70 ms ([record](experiments/2026-12-12-qwen4-round-11.md)). The passes are bound by device time, not by the host: tracing them saved 0 to 7% ([record](experiments/2026-12-10-qwen4-round-8.md)).
- A prefill pass of up to 128 tokens costs about 195 ms, of which its layers outside attention take 130 ms on the device ([record](experiments/2026-12-10-qwen4-round-8.md)). An agent turn of up to 1024 new tokens runs one pass ([record](experiments/2026-12-09-qwen4-round-6.md)).
- The KV cache holds about 167K tokens for all lanes together with four, 203K with one.
- 256K tokens fit only with BFP4 values, which raise the KL of a 6K text from 0.036 to 0.041 and of a 64K text from 0.074 to 0.116. A 190K prompt takes about 160 s to prefill and a 256K one about 235 s ([record](experiments/2026-12-12-qwen4-round-11.md)). A decode step of one lane takes 25.9 ms at 4K and 30.2 ms at 190K ([record](experiments/2026-12-12-qwen4-round-10.md)).
- Every program in ttnn's cache keeps its kernel binaries in DRAM until the server stops, so prefill ops must not take a pass's position as an attribute: a position-dependent op leaks DRAM with every new position ([record](experiments/2026-12-11-qwen4-round-9.md)).
- Requests that need vLLM's sampler decode more slowly under MTP, about 107 tok/s for greedy with logprobs, because each step reads full logits.
- The streamed `tool_choice: "required"` request returns the tool call as text: vLLM's streaming front end gives it no grammar and does not parse it.

Measurements: [round 11](experiments/2026-12-12-qwen4-round-11.md), [round 10](experiments/2026-12-12-qwen4-round-10.md), [round 9](experiments/2026-12-11-qwen4-round-9.md), [round 8](experiments/2026-12-10-qwen4-round-8.md), [round 7](experiments/2026-12-10-qwen4-round-7.md), [round 6](experiments/2026-12-09-qwen4-round-6.md), [decode bounds](experiments/2026-12-09-qwen4-decode-bounds.md), [serving round 3](experiments/2026-12-09-qwen4-serving-round-3.md), [agent serving round 2](experiments/2026-12-09-qwen4-agent-serving-round-2.md), [agentic serving record](experiments/2026-12-09-qwen4-agentic-serving.md), [consolidation record](experiments/2026-12-08-qwen4-consolidation.md).

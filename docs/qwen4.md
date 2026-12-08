# Serving Qwen4-35B-A3B on an N300d

Run `pixi install --locked`. Download the original BF16 checkpoint, then start the server, which listens on 127.0.0.1:8000:

    pixi run hf download Qwen/Qwen4-35B-A3B --revision e45bb9529f2e6c3f4c2c91984926a3e1619f296d
    just serve-qwen4      # greedy MTP with 3 drafts, 4 requests at once, model "qwen4"
    just serve-qwen4 1 8  # 1 draft, 8 requests at once
    just serve-qwen4 0    # target only, any sampling option

The recipe serves up to `seqs` requests at once (4 by default) with a 16K context. A step holds at most 16 rows, so `seqs` times drafts plus one must not exceed 16. Pass `--max-model-len` to change it. With MTP, the server accepts greedy requests and sampled ones with top-k up to 64 (the checkpoint's defaults are temperature 1, top-k 20 and top-p 0.95), without logprobs, penalties or structured output. With 0 drafts, the backend samples every token from the model's logits, so sampling, logprobs and structured output work. The first start packs the weights into `cache/qwen4/`, which takes a few minutes. Later starts load the cache in about 15 s.

    # from a vllm-tenstorrent checkout beside tt-models
    pixi run python ../vllm-tenstorrent/scripts/bench_agentic.py --label qwen4 \
        --model qwen4 --tokenizer Qwen/Qwen4-35B-A3B --trust-remote-code

## Architecture

`src/tt_models/models/qwen4/tenstorrent.py` implements vllm-tenstorrent's model interface for `Qwen4MoeForConditionalGeneration`. It drives the device decoder in `model.py`.

### Decoder

A step runs 1, 2, 4 or 8 consecutive tokens of each of 1, 2, 4 or 8 requests (lanes) as rows: the other programs see one tile of rows, and the GDN program reads each lane's state. Each of the 40 layers mixes the four residual streams into the block input (`ops/hyper.py`), runs the Gated DeltaNet (`linear_attention.py`, `ops/gdn.py`) or attention block (`attention.py`), mixes again and runs the MoE block (`moe.py`). Layer 1 also adds the PLE block's n-gram features (`ple_block.py`), whose rows the host looks up (`ple.py`) while layer 0 runs. The streams stay replicated on both chips; the blocks split their heads and experts over the chips and exchange partial sums. The layers after the PLE layer run next to Gemma 4's weight prefetcher. A step is three traces, and the host writes the next step's inputs while one runs.

The GDN cache keeps the recurrent state before the last step and what each of its tokens adds, so the next step commits the accepted rows first and a rejected draft costs nothing to undo.

### MTP

The MTP layer drafts the token after the next from the target's residual streams and the next token, then chains further drafts from its own streams. A step verifies the last token and its drafts as rows and commits the rows up to the first rejected draft. Prompt chunks also run the MTP layer, so its KV cache covers the prompt. The target head returns each row's 64 largest logits. A greedy request accepts the drafts that are the argmax. A sampled request accepts draft d with probability p(d) and draws a rejected position from p without d, so speculation does not change the sampling distribution (`sampling.py`). Steps of different widths round differently, so greedy text can differ from target-only decoding at near-ties. Accuracy is the same at every width ([record](experiments/2026-12-08-qwen4-consolidation.md)).

### Sequence state and prefix reuse

Each lane holds one request's GDN states and PLE history, 56 MB per chip. The attention caches are vLLM's paged KV blocks, so vLLM's prefix cache tells the model how many tokens of a request are already computed. Running requests keep lanes 0 to n - 1, because a step costs as much as its highest lane. A new request takes the lane whose sequence it continues, as the next turn of a conversation does. Otherwise the model restores the longest snapshot that the request starts with, or starts over.

The prefix cache holds whole blocks of 64 tokens, so each lane also keeps its state at the last block boundary it crossed. The model also saves snapshots before the last token of the two latest prompts and at prompt positions 1024, 2048, 4096 and so on, so conversations that share a system prompt reuse most of it. `snapshots` in `additional_config.tenstorrent` caps the general snapshots (2 by default), and the model keeps fewer when DRAM runs short ([record](experiments/2026-12-08-qwen4-batched-decode.md)).

### Attention

QSA selects 2048 tokens in blocks of four from longer contexts. The device attends to every token instead, which is exact up to 2051 tokens. At 6K tokens, the BF16 reference with dense attention stays at 0.012 nats mean KL from QSA, well below the quantization error ([record](experiments/2026-12-08-qwen4-consolidation.md)).

### Precision

Routed experts are BFP4. Projections, the LM head and the MTP layer's dense weights are BFP8. The KV cache is BF16, and the GDN states are FP32. The MTP draft head uses a BFP4 copy of the first 65,536 rows of the LM head.

## Limits

- Routed experts read their weights at the DRAM limit, so busy lanes share about 250 tok/s at most ([record](experiments/2026-12-08-qwen4-batched-decode.md)).
- Prefill passes run one lane at a time and stall the other lanes' decode.
- Prompts prefill in passes of up to 1024 rows at about 1,650 tok/s, so a cold 9K-token prompt takes about 3.8 s ([record](experiments/2026-12-08-qwen4-prefill-passes.md)).
- Contexts past 2K tokens use dense attention, not QSA.
- The KV cache holds about 27K tokens for all lanes together with four lanes and the default snapshots.
- MTP serves only requests with top-k up to 64.

Measurements: [consolidation record](experiments/2026-12-08-qwen4-consolidation.md).

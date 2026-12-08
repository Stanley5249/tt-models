# Serving Qwen4-35B-A3B on an N300d

Check out vllm-tenstorrent's `feat/qwen4` branch beside tt-models and run `pixi install --locked`. Download the original BF16 checkpoint, then start the server, which listens on 127.0.0.1:8000:

    pixi run hf download Qwen/Qwen4-35B-A3B --revision e45bb9529f2e6c3f4c2c91984926a3e1619f296d
    just serve-qwen4      # greedy MTP with 3 drafts, model "qwen4"
    just serve-qwen4 1    # 1 draft
    just serve-qwen4 0    # target only, any sampling option

The recipe serves one request at a time with a 16K context. Pass `--max-model-len` to change it. With MTP, the server accepts only greedy requests without logprobs or structured output. With 0 drafts, the backend samples every token from the model's logits, so sampling, logprobs and structured output work. The first start packs the weights into `cache/qwen4/`, which takes a few minutes. Later starts load the cache in about 15 s.

    pixi run python ../vllm-tenstorrent/scripts/bench_agentic.py --label qwen4 \
        --model qwen4 --tokenizer Qwen/Qwen4-35B-A3B --trust-remote-code

## Architecture

`src/tt_models/models/qwen4/tenstorrent.py` implements vllm-tenstorrent's model interface for `Qwen4MoeForConditionalGeneration`. It drives the device decoder in `model.py`. Speculative decoding needs vllm-tenstorrent's `feat/qwen4` branch.

### Decoder

A step runs 1, 2, 4 or 8 consecutive tokens of the sequence as rows. Each of the 40 layers mixes the four residual streams into the block input (`ops/hyper.py`), runs the Gated DeltaNet (`linear_attention.py`, `ops/gdn.py`) or attention block (`attention.py`), mixes again and runs the MoE block (`moe.py`). Layer 1 also adds the PLE block's n-gram features (`ple_block.py`), whose rows the host looks up (`ple.py`) while layer 0 runs. The streams stay replicated on both chips; the blocks split their heads and experts over the chips and exchange partial sums. The layers after the PLE layer run next to Gemma 4's weight prefetcher. A step is three traces, and the host writes the next step's inputs while one runs.

The GDN cache keeps the recurrent state before the last step and what each of its tokens adds, so the next step commits the accepted rows first and a rejected draft costs nothing to undo.

### MTP

The MTP layer drafts the token after the next from the target's residual streams and the next token, then chains further drafts from its own streams. A step verifies the last token and its drafts as rows and commits the rows up to the first wrong draft. Prompt chunks also run the MTP layer, so its KV cache covers the prompt. Verification compares greedy tokens, so speculation does not change the sampling distribution. Steps of different widths round differently, so greedy text can differ from target-only decoding at near-ties. Accuracy is the same at every width ([record](experiments/2026-12-08-qwen4-consolidation.md)).

### Sequence state and prefix reuse

The device holds one sequence: its attention caches, GDN states and PLE history. The model owns its KV pages and declares one sequence of `--max-model-len` tokens to vLLM. A request continues the device's sequence when it starts with the committed tokens, as the next turn of a conversation does. Otherwise the model restores the longest snapshot of the sequence state that the request starts with, or starts over. It saves snapshots before the last token of the two latest prompts and at prompt positions 1024, 2048, 4096 and so on. Conversations that share a system prompt therefore reuse most of it. Each snapshot takes 84 MB per chip. `snapshots` in `additional_config.tenstorrent` caps their number (8 by default), and the model keeps fewer when DRAM runs short.

### Attention

QSA selects 2048 tokens in blocks of four from longer contexts. The device attends to every token instead, which is exact up to 2051 tokens. At 6K tokens, the BF16 reference with dense attention stays at 0.012 nats mean KL from QSA, well below the quantization error ([record](experiments/2026-12-08-qwen4-consolidation.md)).

### Precision

Routed experts are BFP4. Projections, the LM head and the MTP layer's dense weights are BFP8. The KV cache is BF16, and the GDN states are FP32. The MTP draft head uses a BFP4 copy of the first 65,536 rows of the LM head.

## Limits

- One request at a time: concurrent requests wait in vLLM's queue.
- Prompts prefill in passes of up to 1024 rows at about 1,650 tok/s, so a cold 9K-token prompt takes about 3.8 s ([record](experiments/2026-12-08-qwen4-prefill-passes.md)).
- Contexts past 2K tokens use dense attention, not QSA.
- DRAM limits the context to about 16K tokens with snapshots, or 32K without.
- MTP verification is greedy only.

Measurements: [consolidation record](experiments/2026-12-08-qwen4-consolidation.md).

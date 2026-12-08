# Serve Qwen4-35B-A3B on Wormhole N300d

Check out `vllm-tenstorrent` beside `tt-models` and run `pixi install --locked` from `tt-models`. Use a backend checkout that includes e8672b for the speculative runner interface. Download and use the original BF16 checkpoint with its tokenizer.

```sh
snapshot=$(pixi run hf download Qwen/Qwen4-35B-A3B --revision e45bb9529f2e6c3f4c2c91984926a3e1619f296d --quiet)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VLLM_USE_RUST_FRONTEND=1 pixi run vllm serve "$snapshot" \
    --host 127.0.0.1 --served-model-name qwen4 --language-model-only --trust-remote-code \
    --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 256 \
    --kv-cache-memory-bytes 2147483648 --enable-prefix-caching --no-async-scheduling \
    --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

Use temperature zero with MTP. To serve with sampling, logprobs or structured output, omit `--speculative-config`. The server warms up on startup. The first launch also packs weights under `cache/qwen4/`. The vLLM KV manager accounts for request capacity while the model owns host-side KV, indexer and recurrent state. Use `--kv-cache-memory-bytes` to size the token pool. GDN state and temporary tensors also use host RAM. With prefix caching enabled, the model uses up to two snapshots at 1K, 2K, 4K or 8K tokens and replays earlier tokens when a matching snapshot is unavailable.

The default target keeps routed experts in BFP4 and the vocabulary projection in BFP8 across both chips. It runs PLE lookups, Gated Residual, Gated DeltaNet and sparse attention on the host. The device GDN and Gated Residual component tests exercise the original checkpoint weights. The model also runs the checkpoint's MTP layer with resident routed experts. The [standalone device decoder](../src/tt_models/models/qwen4/model.py) has its own generation loop with chained drafts. The vLLM command above uses the hybrid path with one draft. Set `resident_gdn_blocks: true` in `additional_config.tenstorrent` to try complete consecutive GDN blocks on-device during decode. This transfers each sequence's convolution and recurrent state after prefill and keeps PLE and QSA on the host. See the [device block experiment](experiments/2026-12-08-qwen4-device-block.md).

Set `int4_ple`, `dense_int8_mib` or `prefill_chunk` through `additional_config.tenstorrent`. Use `int4_ple: false` for BF16 embeddings and `dense_int8_mib: 0` for BF16 dense projections. The prefill chunk is a multiple of 32 tokens from 32 to 256.

```sh
pixi run python scripts/serve/bench_tis.py qwen4 c1-128-128-n8 \
    --model qwen4 --tokenizer "$snapshot" --trust-remote-code
pixi run python ../vllm-tenstorrent/scripts/bench_agentic.py --label qwen4 \
    --model qwen4 --tokenizer "$snapshot" --trust-remote-code
```

See the [bring-up measurements](experiments/2026-12-08-qwen4-n300d.md) for measured throughput, accuracy and context.

## Single-request traced serving

For a single request within the dense causal attention window, use the same checkpoint and Rust frontend with the target-only device decoder. The server returns target logits to the backend sampler, including for constrained decoding and logprobs.

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VLLM_USE_RUST_FRONTEND=1 pixi run vllm serve "$snapshot" \
    --host 127.0.0.1 --served-model-name qwen4 --language-model-only --trust-remote-code \
    --max-model-len 2048 --max-num-seqs 1 --max-num-batched-tokens 256 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"tenstorrent":{"model":"tt_models.models.qwen4.traced:TracedQwen4"}}'
```

Packed trace weights live under `cache/qwen4-decode/`. See the [serving benchmark and verification-width experiment](experiments/2026-12-08-qwen4-traced-serving.md).

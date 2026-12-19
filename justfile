set default-list
set dotenv-load

host := env("HOST", "127.0.0.1")
port := env("PORT", "8000")
# Optional command to run before vllm serve in the Pixi environment.
launcher := env("LAUNCHER", "")
# Seconds without progress on the device after which the Inkling 2 server stops.
timeout := env("DEVICE_TIMEOUT", "30")

# Serve Gemma 4 26B-A4B as model "gemma4"; extra vllm serve flags pass through.
serve-gemma4 checkpoint="google/gemma-4-26B-A4B-it" *args:
    pixi run {{ launcher }} vllm serve "{{ checkpoint }}" \
        --host "{{ host }}" \
        --port "{{ port }}" \
        --served-model-name gemma4 \
        --block-size 64 \
        --max-num-seqs 16 \
        --max-model-len 32768 \
        --max-num-batched-tokens 1024 \
        --language-model-only \
        --enable-auto-tool-choice \
        --reasoning-parser gemma4 \
        --tool-parser-plugin src/tt_models/models/gemma4/tool_parser.py \
        --tool-call-parser gemma4 \
        --default-chat-template-kwargs '{"enable_thinking": true}' \
        --shutdown-timeout 0 \
        {{ args }}

# Serve Qwen4-35B-A3B as model "qwen4" with MTP drafts (0 for target-only), with a 192K context for up to 2 sequences,
# 160K for 4 and 64K for 8; prompts run in chunks of up to 1024 tokens, so other requests decode between their passes;
# extra vllm serve flags pass through.
serve-qwen4 drafts="3" seqs="4" checkpoint="Qwen/Qwen4-35B-A3B" revision="e45bb9529f2e6c3f4c2c91984926a3e1619f296d" *args:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 pixi run {{ launcher }} vllm serve "{{ checkpoint }}" \
        --revision "{{ revision }}" \
        --tokenizer-revision "{{ revision }}" \
        --host "{{ host }}" \
        --port "{{ port }}" \
        --served-model-name qwen4 \
        --language-model-only \
        --trust-remote-code \
        --max-num-seqs "{{ seqs }}" \
        --block-size 64 \
        --max-model-len {{ if seqs == "8" { "65536" } else if seqs == "4" { "163840" } else { "196608" } }} \
        --max-num-batched-tokens 1024 \
        --no-async-scheduling \
        --enable-auto-tool-choice \
        --reasoning-parser qwen4 \
        --tool-call-parser qwen4 \
        --shutdown-timeout 0 \
        {{ if drafts == "0" { "" } else { "--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":" + drafts + "}'" } }} \
        {{ args }}

# Serve Inkling 2 Mini as model "inkling2" with its own block drafter. The model samples from the 64 most likely
# tokens, and requests for more get slower steps. `seqs` requests share the KV cache; extra vllm serve flags pass through.
serve-inkling2 seqs="4" checkpoint="thinkingmachines/Inkling-2-Mini" *args:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TT_METAL_OPERATION_TIMEOUT_SECONDS={{ timeout }} \
        pixi run {{ launcher }} vllm serve "{{ checkpoint }}" \
        --host "{{ host }}" \
        --port "{{ port }}" \
        --served-model-name inkling2 \
        --language-model-only \
        --max-num-seqs "{{ seqs }}" \
        --block-size 64 \
        --max-model-len 262144 \
        --max-num-batched-tokens 1024 \
        --prefix-cache-retention-interval 256 \
        --no-async-scheduling \
        --enable-auto-tool-choice \
        --reasoning-parser inkling \
        --tool-call-parser inkling \
        --override-generation-config '{"top_k":64}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":7}' \
        --shutdown-timeout 0 \
        {{ args }}

# Start the Pi coding agent on a served model, configured by scripts/serve/pi.
pi-agent model="qwen4":
    pi --agent-dir scripts/serve/pi --model "tt-vllm/{{ model }}"

# Format every source file.
[parallel]
fmt: _oxfmt (_ruff "format") _just-fmt

# Format, then apply the linter's automatic fixes.
fix: fmt (_ruff "check" "--fix")

# Lint Python and TOML.
lint: (_ruff "check" "--output-format=concise")
    tombi --quiet lint

# Type-check Python against the runtime environment.
typecheck:
    pixi run pyrefly check --progress-bar=no --output-format=min-text

# Fast local gate: format checks, lint and type check.
[parallel]
check: (_oxfmt "--check") (_ruff "format" "--check") (_just-fmt "--check") lint typecheck

# Host tests; `pixi run pytest -m device` runs the N300 ones.
test:
    pixi run pytest --quiet

# Everything CI would run: the gate and the host tests.
ci: check test

_ruff *args:
    pixi run ruff --quiet {{ args }}

_oxfmt *args:
    bunx oxfmt@latest {{ args }}

_just-fmt *args:
    just --fmt {{ args }}

set default-list
set dotenv-load
set positional-arguments

# Overridable from .env; see .env.example.
export MESH_DEVICE := env("MESH_DEVICE", "N300")
host := env("HOST", "127.0.0.1")
port := env("PORT", "8000")
export GEMMA4_MODEL := env("GEMMA4_MODEL", "google/gemma-4-26B-A4B-it")
export GEMMA4_TOKENIZER := env("GEMMA4_TOKENIZER", "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized")

# Install the runtime environment.
install:
    pixi install

# vllm-tenstorrent runs the model and vLLM's Python frontend serves the API
# (docs/serving.md). A step holds at most 1024 tokens, so its prefill fits one
# pass, and vllm-tenstorrent ends prefill chunks on the 128-token KV block
# grid. A shutdown timeout lets the worker close the mesh and reset the
# fabric; with vLLM's default of 0 the engine is killed with the device open.
# The served name must match the client's model ID. The tokenizer comes from
# the QAT snapshot, whose tokenizer_config.json lists Gemma 4's special tokens
# and which the checkpoint comparison served with.
[doc("Serve Gemma 4 26B-A4B as model \"gemma4\"; extra vllm serve flags pass through.")]
serve-gemma4 *args:
    export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-0}"; \
    if [ "$VLLM_USE_RUST_FRONTEND" = 0 ]; then \
        set -- --tool-parser-plugin src/tt_models/models/gemma4/tool_parser.py --tool-call-parser gemma4_tt "$@"; \
    else \
        set -- --tool-call-parser gemma4 "$@"; \
    fi; \
    pixi run vllm serve "$GEMMA4_MODEL" \
        --tokenizer "$GEMMA4_TOKENIZER" \
        --host "{{ host }}" --port "{{ port }}" \
        --served-model-name gemma4 \
        --block-size 64 \
        --max-num-seqs 16 \
        --max-model-len 32768 \
        --max-num-batched-tokens 1024 \
        --language-model-only \
        --enable-auto-tool-choice \
        --reasoning-parser gemma4 \
        --default-chat-template-kwargs '{"enable_thinking": true}' \
        --shutdown-timeout 60 \
        "$@"

# Format every source file.
[parallel]
fmt: _fmt-ruff _fmt-oxfmt _fmt-just

# Format, then apply the linter's automatic fixes.
fix: fmt
    ruff check --fix --quiet

# Lint Python, warnings as errors.
lint:
    ruff check --quiet

# Type-check Python against the runtime environment.
typecheck:
    pixi run pyrefly check

# Fast local gate: format checks, lint and type check.
[parallel]
check: (_fmt-ruff "--check") (_fmt-oxfmt "--check") (_fmt-just "--check") lint typecheck

# Host tests by default; `-m device` runs the N300 ones.
test *args:
    pixi run pytest "$@"

# Everything CI would run: the gate and the host tests.
ci: check test

_fmt-ruff flag="":
    ruff format --quiet {{ flag }}

_fmt-oxfmt flag="":
    bunx oxfmt@latest {{ flag }}

_fmt-just flag="":
    just --fmt {{ flag }}

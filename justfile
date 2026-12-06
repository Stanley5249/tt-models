set default-list
set dotenv-load

host := env("HOST", "127.0.0.1")
port := env("PORT", "8000")

# Serve Gemma 4 26B-A4B as model "gemma4"; extra vllm serve flags pass through.
serve-gemma4 checkpoint="google/gemma-4-26B-A4B-it" *args:
    pixi run vllm serve "{{ checkpoint }}" \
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
        --shutdown-timeout 60 \
        {{ args }}

# Format every source file.
[parallel]
fmt: _oxfmt (_ruff "format") _just-fmt

# Format, then apply the linter's automatic fixes.
fix: fmt (_ruff "check" "--fix")

# Lint Python, warnings as errors.
lint: (_ruff "check" "--output-format=concise")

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

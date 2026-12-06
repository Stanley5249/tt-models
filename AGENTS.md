# tt-models

## Checks

- `just check` runs the format checks, ruff and pyrefly.
- `just test` runs the host tests, and `pixi run pytest -m device` the N300 ones.

## Configuration

Follow vllm-tenstorrent's configuration rules in its `AGENTS.md`: vLLM settings stay vLLM flags or config files, and model settings are keys of `additional_config["tenstorrent"]` in the model's Pydantic `config_type`, such as `Gemma4Config`. Add no `GEMMA4_` environment variables. Declare every third-party package that `src/` imports in `[project.dependencies]`, and the scripts' imports in the `dev` group.

## Documentation

- Use [docs/glossary.md](docs/glossary.md) for shared terminology. Define terms there and explain them briefly on first use when a report needs it.

## Privacy

The repository is public. Commit authorship and the local paths in experiment logs are public on purpose. Never commit tokens, credentials or `.env`.

## Common mistakes

Seen on this machine; the root causes are unknown.

- After a server stops, the next device job can fail at init with "Timeout waiting for Ethernet core service remote IO request". Reset the card with `tt-smi -r` and log the reset in `logs/card-resets.log`.
- A host-only ttnn conversion, such as `ttnn.from_torch(..., dtype=ttnn.bfloat4_b)` without a device, starts the device cluster and can break a device job running next to it. CPU-only code emulates BFP formats in torch instead, as `scripts/accuracy/head_bound.py` did at `787eb71`.
- Killing a wrapper's PID, such as `pixi run bash script.sh`, can leave the server running. Send SIGTERM to the Python `vllm serve` process (`pgrep -f 'bin/vllm serve'`), not to the port's listener, which is the Rust frontend `vllm-rs`: killing that leaves the engine holding the device. Then check that no `EngineCore` remains and the port is free.

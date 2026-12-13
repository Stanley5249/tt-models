# tt-models

## Checks

Every device check needs the N300 to itself. `py` stands for `pixi run python`.

| Change | Check | Time |
| --- | --- | --- |
| Any | `just ci`: format checks, ruff, pyrefly and host tests | 10 s |
| Qwen4 code that must keep its numerics | `py scripts/suite.py kl <out> --baseline <base>`, which fails unless the device logits repeat | 30 s |
| Qwen4 model or serving code | `py scripts/suite.py quick <out> --baseline <base>` | 2.5 min |
| Gemma 4 or shared code | `py scripts/suite.py quick <out> --model gemma4 --baseline <base>` | 2 min |
| Kernels and ops | `pixi run pytest -m device` | 3 min |
| Before merging to main, or a performance claim | `py scripts/suite.py full <out> --baseline <base>` | 26 min |

Make the baseline from `main` with a worktree and `--src .agents/worktrees/baseline`. To check a vllm-tenstorrent change before pinning it, prefix the command with `PYTHONPATH=<vllm-tenstorrent checkout>/src`, so the server imports that checkout instead of the pinned copy; a change to its dependencies or entry points needs a real install. The suite exits nonzero on a failed step or a regression, and keeps every log in `<out>`. `results.json` there is the record to cite.

## Configuration

Follow vllm-tenstorrent's configuration rules in its `AGENTS.md`: vLLM settings stay vLLM flags or config files, and model settings are keys of `additional_config["tenstorrent"]` in the model's Pydantic `config_type`, such as `Gemma4Config`. Add no `GEMMA4_` environment variables. Declare every third-party package that `src/` imports in `[project.dependencies]`, and the scripts' imports in the `dev` group.

## Documentation

- Use [docs/glossary.md](docs/glossary.md) for shared terminology. Define terms there and explain them briefly on first use when a report needs it.
- Record a decision in [docs/experiments/](docs/experiments/README.md) with the suite's `results.json`. Delete raw profiler captures under `artifacts/` once their record is written.

## Privacy

The repository is public. Commit authorship and the local paths in experiment logs are public on purpose. Never commit tokens, credentials or `.env`.

## Common mistakes

Seen on this machine; the root causes are unknown.

- After a server stops, the next device job can fail at init with "Timeout waiting for Ethernet core service remote IO request". Reset the card with `tt-smi -r` and log the reset in `logs/card-resets.log`.
- A host-only ttnn conversion, such as `ttnn.from_torch(..., dtype=ttnn.bfloat4_b)` without a device, starts the device cluster and can break a device job running next to it. CPU-only code emulates BFP formats in torch instead, as `scripts/accuracy/head_bound.py` did at `787eb71`.
- To stop a server that the suite did not start, send SIGTERM to the Python `vllm serve` process (`pgrep -f 'bin/vllm serve'`). Killing a wrapper such as `just` or the port's listener, the Rust frontend `vllm-rs`, leaves the engine holding the device. Then check that no `EngineCore` remains and the port is free.

# tt-models

Use the [`tenstorrent` skill](https://github.com/Stanley5249/tt-skills/blob/main/skills/tenstorrent/SKILL.md) for TTNN bring-up, kernel debugging, profiling and model validation.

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

## N300 access

- Emulate BFP formats in torch for CPU-only checks. Even a host conversion with `ttnn.from_torch` can start the cluster on this setup.
- Let `scripts/suite.py` stop its own server. For a [manual server](docs/serving.md#stopping-the-server), signal only the Python `vllm serve` process you started.
- If the next device job fails at startup with "Timeout waiting for Ethernet core service remote IO request", check that the card is idle before resetting it with `tt-smi -r`. Log the reset in `logs/card-resets.log`.

# tt-models

Use the [`tenstorrent` skill](https://github.com/Stanley5249/tt-skills/blob/main/skills/tenstorrent/SKILL.md) for N300d recovery, kernel debugging and profiling. [Contributing](CONTRIBUTING.md) lists the commit scopes.

## Checks

While you iterate, let the global [tt-pilot](https://github.com/Stanley5249/tt-pilot#install) keep the model loaded. On Qwen4 the first run takes about 45 s and the next ones 4 to 7 s. `scripts/accuracy/qwen4_kl.py` works the same way.

    pixi run tt-pilot run scripts/bench/steps.py qwen4
    pixi run tt-pilot stop

When the change is ready, run the checks that match it once. Each device check needs the N300 to itself, so stop tt-pilot and any server first. `py` stands for `pixi run python`.

| Change | Check | Time |
| --- | --- | --- |
| Any | `just ci` | 10 s |
| Qwen4 code that must keep its numerics | `py scripts/suite.py kl <out> --baseline <base>`, which fails unless the device logits repeat | 1 min |
| Qwen4 model or serving code | `py scripts/suite.py quick <out> --baseline <base>` | 4 to 5 min |
| Qwen4 KV cache, attention or long contexts | `py scripts/suite.py long <out> --baseline <base>` | 7 min |
| Gemma 4 or shared code | `py scripts/suite.py quick <out> --model gemma4 --baseline <base>` | 2 min |
| Kernels and ops | `pixi run pytest -m device` | 50 s |
| Serving, chat templates or the [Pi provider](scripts/serve/pi/models.json) | `pixi run pytest tests/serve/test_pi.py -m server --serve-model <name>` with that model's server running | 10 s |
| New Qwen4 numerics in a release, or a performance claim | `py scripts/suite.py full <out> --baseline <base>` | 26 min |

`full` does not block a commit or a merge. Say when you skipped it.

Make the baseline from a `main` worktree with `--src .agents/worktrees/baseline`. To test a vllm-tenstorrent checkout before pinning it, set `PYTHONPATH=<checkout>/src`. A change to its dependencies or entry points needs a real install.

## Configuration

Follow the [backend configuration rules](https://github.com/Stanley5249/vllm-tenstorrent/blob/main/AGENTS.md#configuration). Declare model settings in the model's Pydantic `config_type`, such as `Gemma4Config`, instead of adding `GEMMA4_` environment variables. Declare what `src/` imports in `[project.dependencies]` and what the scripts import in the `dev` group.

## Documentation

- Put a model's constraints and the reasons for them in its [serving guide](docs/serve/README.md). Put measurements in a dated [experiment record](docs/experiments/README.md) and leave old records as they are.
- Shared terms belong in the [Tenstorrent glossary](https://github.com/Stanley5249/tt-skills/blob/main/skills/tenstorrent/references/glossary.md). Explain a term of one model in its serving guide.
- The repository is public. The commit authorship and local paths in experiment logs are public on purpose.

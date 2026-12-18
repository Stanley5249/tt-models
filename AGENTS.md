# tt-models

Follow the [commit conventions](CONTRIBUTING.md).

Use the [`tenstorrent` skill](https://github.com/Stanley5249/tt-skills/blob/main/skills/tenstorrent/SKILL.md) for N300d access and recovery, TTNN bring-up, kernel debugging, profiling and model validation.

## Checks

Every device check needs the N300 to itself. `py` stands for `pixi run python`.

Let `scripts/suite.py` stop its own server. For manual runs, follow [Stopping the server](docs/serving.md#stopping-the-server). Use `mktemp -d` for the session's manual server logs and debugging notes.

Reset only an idle card. Record the reason, action and outcome in the session notes. Document recurring failures in the [experiment record](docs/experiments/README.md).

| Change | Check | Time |
| --- | --- | --- |
| Any | `just ci`: format checks, ruff, pyrefly and host tests | 10 s |
| Qwen4 code that must keep its numerics | `py scripts/suite.py kl <out> --baseline <base>`, which fails unless the device logits repeat | 30 s |
| Qwen4 model or serving code | `py scripts/suite.py quick <out> --baseline <base>` | 2.5 min |
| Gemma 4 or shared code | `py scripts/suite.py quick <out> --model gemma4 --baseline <base>` | 2 min |
| Kernels and ops | `pixi run tt-warm run -m pytest -q -m device` | 40 s |
| Serving, chat templates or the [Pi provider](scripts/serve/pi/models.json) | `pixi run pytest tests/serve/test_pi.py -m server --serve-model <name>` with that model's server running, for each model | 10 s |
| Before merging to main, or a performance claim | `py scripts/suite.py full <out> --baseline <base>` | 26 min |

Make the baseline from `main` with a worktree and `--src .agents/worktrees/baseline`. To check a vllm-tenstorrent change before pinning it, prefix the command with `PYTHONPATH=<vllm-tenstorrent checkout>/src`, so the server imports that checkout instead of the pinned copy; a change to its dependencies or entry points needs a real install. The suite exits nonzero on a failed step or a regression, and keeps every log in `<out>`. It prints each step's output as it arrives and a heartbeat every minute with the engine's steps and requests from `/metrics`. A step whose requests see no engine step for 5 minutes stops as stalled. This needs `/metrics` to answer; otherwise the step's timeout applies. Before stopping, the suite asks EngineCore to print its stacks into `server.log`. Record which runner each side of a comparison loaded, and use the same one for both. Use its `results.json` to extract the metrics for the record.

## Optimization

Collect every idea for a program or a step first, then test all of them with one [`tt-warm compare`](docs/tt-warm.md#compare-many-ideas-with-one-command). It blocks until the verdicts are known, so you need no polling. Check the experiment records before you repeat an idea.

## Configuration

Follow the [backend configuration rules](https://github.com/Stanley5249/vllm-tenstorrent/blob/main/AGENTS.md#configuration). Declare model settings in the model's Pydantic `config_type`, such as `Gemma4Config`. Add no `GEMMA4_` environment variables. Declare every third-party package that `src/` imports in `[project.dependencies]`, and the scripts' imports in the `dev` group.

## Documentation

- Choose the layout that makes the reader's question easiest to answer.
- Check related experiments before stating a conclusion. Look for changes in the workload, reference model or measurement method.
- Keep model constraints and the decisions behind them in the [Gemma 4](docs/serving.md#architecture) and [Qwen4](docs/qwen4.md#architecture) guides. Use reports to explain how an optimization worked and link to the experiments behind it.
- Keep advice while it affects a choice. When guidance changes, preserve the evidence in the dated record. Quote only measurements that help readers choose.
- Keep project instructions self-contained. Put verified TT terms and reusable techniques in the Tenstorrent skill with sources and conditions.
- Explain recurring inference terms in the [glossary](docs/glossary.md). Keep historical timer details with the report. Explain unfamiliar terms on first use.
- Keep runs under `artifacts/`. Include only the suite metrics needed for the [experiment record](docs/experiments/README.md).
- Follow the [evidence and cleanup rules](https://github.com/Stanley5249/tt-skills/blob/main/skills/tenstorrent/references/profiling.md#keep-evidence-for-a-decision). Verify that a clean checkout suffices to review the result. You may remove obsolete outputs from earlier runs under those rules.

## Privacy

The repository is public. Commit authorship and the local paths in experiment logs are public on purpose. Never commit tokens, credentials or `.env`.

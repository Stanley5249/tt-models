# Documentation

Start with the [serving guides](serve/README.md) to choose a model and run it on the N300d. The [glossary](https://github.com/Stanley5249/tt-skills/blob/main/skills/tenstorrent/references/glossary.md) explains the terms that the guides use.

## Find an earlier result

- Look up a decision by question in the [Gemma 4](experiments/README.md#gemma-4), [Qwen4](experiments/README.md#qwen4-optimization-rounds) or [Inkling 2 Mini](experiments/README.md#inkling-2-mini) records. Check the [measurement conditions](experiments/README.md#compare-measurements) before comparing runs.
- Follow the [profiling report](reports/README.md) to see how Gemma 4 decode changed. The [integration record](experiments/2026-11-29-gemma4-integration.md) shows which changes carried over to the shared backend.

## Development

Use the [validation suite](experiments/2026-12-13-validation-suite.md) to choose checks for a change. Reserve the N300 before running device checks. Follow the [Gemma 4 checks](serve/gemma4.md#checking-a-change) or the [Qwen4 baseline comparison](serve/qwen4.md#checking-a-change). Keep raw runs in `artifacts/` and link to experiment records from the model guides.

Register each new model under its Hugging Face architecture in `vllm_tenstorrent.models` in [pyproject.toml](../pyproject.toml). Keep model code in `src/tt_models/models/<name>/` and move code shared by two models to `src/tt_models/common/`. Give each served model a `serve-<name>` recipe and an entry in the [Pi provider](../scripts/serve/pi/models.json). The [Pi checks](../tests/serve/test_pi.py) compare the two on the host and run Pi against a live server. Try each thinking level the entry offers with `pi --agent-dir scripts/serve/pi --model tt-vllm/<name> --thinking <level> -p <prompt>`, because the checks run only the highest level and `off`.

When updating TTNN, take the wheel and the `tt-metal` Conda package from the same [release](https://github.com/Stanley5249/tt-metal/releases). Run `pixi lock` after changing the pins.

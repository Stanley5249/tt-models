# Documentation

- [Serving Gemma 4](serving.md) explains the Gemma 4 backend, what it supports and how to check a change.
- [Serving Qwen4](qwen4.md) does the same for Qwen4 on the Wormhole N300d.
- [Validation suite](experiments/2026-12-13-validation-suite.md) explains which check catches what, and how long each takes.
- [Gemma 4 integration](experiments/2026-11-29-gemma4-integration.md) records the changes, correctness checks, and comparison with the prior backend.
- [Optimization reports](reports/README.md) explain how profiling led to changes and link to the supporting evidence.
- [Experiment records](experiments/README.md) explain how to find and record measurements.
- [Glossary](glossary.md) explains how a request runs and what the reported times measure.

## Development

Reserve the N300 before running device checks. Follow the [Gemma 4 checks](serving.md#checking-a-change) or the [Qwen4 baseline comparison](qwen4.md). Keep raw runs in `artifacts/` and link to experiment records from the model guides.

Register each new model under its Hugging Face architecture in `vllm_tenstorrent.models` in [pyproject.toml](../pyproject.toml). Keep model code in `src/tt_models/models/<name>/` and move code shared by two models to `src/tt_models/common/`.

When updating TTNN, take the wheel and the `tt-metal` Conda package from the same [release](https://github.com/Stanley5249/tt-metal/releases). Run `pixi lock` after changing the pins.

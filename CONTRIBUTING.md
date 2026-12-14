# Contributing

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/). Choose the scope by what changed. For example, a fix to the Qwen4 accuracy checker uses `accuracy`, while a fix to the model uses `qwen4`.

- `gemma4`, `qwen4` for model implementations and their guides.
- `common` for code shared by both models.
- `suite` for the validation runner and baseline comparisons.
- `accuracy`, `bench`, `profile`, `serve` for the corresponding directories under `scripts/`.
- `experiments` for experiment records.

Use the same scope for related tests. Omit the scope when no single area fits.

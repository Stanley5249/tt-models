# tt-models

TTNN model implementations served through vLLM on Tenstorrent hardware. Gemma 4 support covers 26B-A4B (Google's original BF16 checkpoint, packed to BFP4 and BFP8 on load) on a Wormhole N300, tensor-parallel over its two chips, with custom generic-op kernels where ttnn ops leave DRAM bandwidth unused.

[Serve Qwen4-35B-A3B on the N300d](docs/qwen4.md).

## Setup

Requirements: Linux x86-64 with glibc 2.34 or newer, a Wormhole N300 with the Tenstorrent kernel driver and tt-smi, [pixi](https://pixi.sh) 0.81 or newer, [just](https://just.systems), and for the checks [ruff](https://docs.astral.sh/ruff/), [pyrefly](https://pyrefly.org) and [bun](https://bun.sh) on `PATH` (for example through `pixi global install`).

The pixi workspace in `pyproject.toml` holds Python 3.12 and this package, installed editable. The Tracy-enabled ttnn wheel and the tt-scope profiler come from one [tt-scope](https://github.com/Stanley5249/tt-scope) release tag through `tt-scope[stable]`; vLLM main (built from source with its Rust frontend, which needs `cargo`), CPU torch and [vllm-tenstorrent](https://github.com/Stanley5249/vllm-tenstorrent) are pinned in `pyproject.toml`. To move a pin, change it, run `pixi lock`, and run the checks in [docs/serving.md](docs/serving.md#checking-a-change). `just --list` shows every recurring command; machine-specific settings go in a git-ignored `.env` (see `.env.example`).

    pixi install
    pixi run hf download google/gemma-4-26B-A4B-it
    pixi run hf download google/gemma-4-26B-A4B-it-qat-q4_0-unquantized

The Gemma 4 code reads checkpoints from the Hugging Face cache and never downloads them. The server loads the original checkpoint ([checkpoint comparison](docs/experiments/2026-12-05-gemma4-weight-sources.md)). The accuracy scripts take their input text and default reference from the QAT checkpoint, and the device tests use random weights but still read its `config.json`. Then start the server, which listens on 127.0.0.1:8000:

    just serve-gemma4          # Gemma 4 26B-A4B as model "gemma4"

The first Gemma start converts the checkpoint into a ttnn weight cache under `cache/` and builds the prefill programs, which takes a while; later starts load the cache.

## Layout

| Path | What |
| --- | --- |
| `src/tt_models/common/` | Shared mesh, checkpoint indexing, weight loading and compute settings |
| `src/tt_models/common/ops/` | Shared programs for weight streams, chip exchange, prefetch, heads and sampling, with kernels in `ops/kernels/` |
| `src/tt_models/models/gemma4/` | Gemma 4 model, attention, MoE, KV cache, serving interface and HF reference |
| `src/tt_models/models/qwen4/` | Qwen4 model, sparse attention, recurrent state, speculative decoding, serving interface and HF reference |
| `scripts/suite.py` | One command that validates a change on the N300 against a baseline run |
| `scripts/serve/` | Checks, quality and Pi replays against a running server |
| `scripts/accuracy/` | Teacher-forced KL against reference logits and greedy checks |
| `scripts/bench/` | Standalone Gemma 4 decode and prefill timing |
| `scripts/profile/` | tt-scope workloads and trace breakdowns |
| `tests/` | pytest: host tests by default, `-m device` for the N300 |
| `docs/serving.md`, `docs/qwen4.md` | How each backend works, what it supports, how to check a change |
| `docs/experiments/` | One dated record per decision, with its data |

A new model goes in `src/tt_models/models/<name>/`, with a class that implements vllm-tenstorrent's `Model` interface, registered for its Hugging Face architecture under `[project.entry-points."vllm_tenstorrent.models"]` in `pyproject.toml`. Code that two models share moves to `common/`.

## Working on it

    just ci                                   # format, lint, types and host tests, 10 s
    pixi run python scripts/suite.py quick artifacts/suite/<label> --baseline artifacts/suite/<base>

The suite takes about 2.5 minutes for Qwen4 and needs the N300 to itself. It checks the device KL and logits, the request lifecycle and one Pi replay against a baseline run, and `full` adds quality, all replays and long context in about 26 minutes. [AGENTS.md](AGENTS.md) lists which check fits which change.

Start with the [documentation index](docs/README.md). Results go to `artifacts/` (not tracked) until they back a decision; then they move into a new doc under [docs/experiments/](docs/experiments/README.md), and README and guides link to it rather than quoting numbers.

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Files adapted from Apache-2.0 projects, marked by SPDX headers, stay Apache-2.0.

# tt-models

Serve language models on a Wormhole N300 with TTNN and [vllm-tenstorrent](https://github.com/Stanley5249/vllm-tenstorrent).

| Model           | Guide                                                |
| --------------- | ---------------------------------------------------- |
| Gemma 4 26B-A4B | [Serving and accuracy](docs/serving.md)              |
| Qwen4-35B-A3B   | [Serving and speculative decoding](docs/qwen4.md)    |
| Inkling 2 Mini  | [Serving and speculative decoding](docs/inkling2.md) |

## Prerequisites

- x86-64 Linux with glibc 2.34 or newer
- [Pixi](https://pixi.prefix.dev/latest/installation/)
- For serving, a Wormhole N300 (tested on N300d), the Tenstorrent driver, tt-smi and 1 GiB hugepages

## Quick start

```sh
pixi global install just
pixi install
```

Choose one model. If Hugging Face denies access, request access on the model page and run `pixi run hf auth login`.

**Gemma 4**

```sh
pixi run hf download google/gemma-4-26B-A4B-it
just serve-gemma4
```

**Qwen4**

Use the same revision as the [server recipe](justfile).

```sh
pixi run hf download Qwen/Qwen4-35B-A3B --revision e45bb9529f2e6c3f4c2c91984926a3e1619f296d
just serve-qwen4
```

**Inkling 2 Mini**

```sh
pixi run hf download thinkingmachines/Inkling-2-Mini --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c
just serve-inkling2
```

The first run packs weights into `cache/`. Once the server starts, check the OpenAI-compatible API from another terminal.

```sh
curl -fsS http://127.0.0.1:8000/v1/models
```

Look for `gemma4`, `qwen4` or `inkling2`. Use that name in requests to `/v1/chat/completions`. To change the server address, set `HOST` or `PORT` in `.env` as shown in [.env.example](.env.example).

## Run a coding agent

[Pi](https://pi.dev) is the coding agent the checks use. Install Pi, start a server, then start Pi on the same model.

```sh
just pi-agent qwen4
```

The recipe uses [scripts/serve/pi](scripts/serve/pi/models.json) as Pi's configuration directory, which holds the `tt-vllm` provider and ignores the state Pi writes there. For other Pi options, such as a one-shot prompt, call Pi with the same directory.

```sh
pi --agent-dir scripts/serve/pi --model tt-vllm/gemma4 -p "Summarize README.md"
```

To use your own Pi setup, copy the `tt-vllm` provider into `~/.pi/agent/models.json`. Keep its `compat` settings, because Pi's defaults would drop thinking control:

- `thinkingFormat: "chat-template"` with `chatTemplateKwargs` sends the thinking level as the chat template argument each model reads.
- `supportsDeveloperRole: false` sends the system prompt with the system role.
- `supportsReasoningEffort: false` stops Pi from sending a top-level `reasoning_effort`.
- `thinkingLevelMap` hides levels the model lacks.

The provider assumes the default address `127.0.0.1:8000` and each recipe's default context length. Change `baseUrl` or `contextWindow` when you change those. See [Qwen4's agent settings](docs/qwen4.md#run-a-coding-agent) for its thinking levels and sampling.

## Development

Run the host checks without a card.

```sh
pixi global install bun tombi
just ci
```

See the [developer guide](docs/README.md#development) for device checks, model registration and dependency updates. See [Contributing](CONTRIBUTING.md) for commit conventions.

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Files adapted from Apache-2.0 projects, marked by SPDX headers, stay Apache-2.0.

# tt-models

Serve language models on a Wormhole N300 with TTNN and [vllm-tenstorrent](https://github.com/Stanley5249/vllm-tenstorrent).

| Model           | Guide                                             |
| --------------- | ------------------------------------------------- |
| Gemma 4 26B-A4B | [Serving and accuracy](docs/serving.md)           |
| Qwen4-35B-A3B   | [Serving and speculative decoding](docs/qwen4.md) |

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

The first run packs weights into `cache/`. Once the server starts, check the OpenAI-compatible API from another terminal.

```sh
curl -fsS http://127.0.0.1:8000/v1/models
```

Look for `gemma4` or `qwen4`. Use that name in requests to `/v1/chat/completions`. To change the server address, set `HOST` or `PORT` in `.env` as shown in [.env.example](.env.example).

## Development

Run the host checks without a card.

```sh
pixi global install bun tombi
just ci
```

See the [developer guide](docs/README.md#development) for device checks, model registration and dependency updates. See [Contributing](CONTRIBUTING.md) for commit conventions.

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Files adapted from Apache-2.0 projects, marked by SPDX headers, stay Apache-2.0.

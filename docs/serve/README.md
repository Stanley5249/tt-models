# Serve a model on the N300d

Follow the [quick start](../../README.md#quick-start) to install the environment and download one checkpoint. Run one server at a time from the repository root.

| Model | Start with defaults | What to choose |
| --- | --- | --- |
| [Gemma 4 26B-A4B](gemma4.md) | `just serve-gemma4` | Use the Python frontend for required or named tool calls. |
| [Qwen4-35B-A3B](qwen4.md) | `just serve-qwen4` | Trade context length for more concurrent requests, or disable drafts for unrestricted sampling. |
| [Inkling 2 Mini](inkling2.md) | `just serve-inkling2` | Choose how many requests share the cache. |

The first launch packs weights and can take several minutes. In another terminal, run `curl http://127.0.0.1:8000/v1/models` to check which model is ready. If you set `HOST` or `PORT`, use that address instead.

## Stopping the server

For a manual run, identify the Python `vllm serve` process started by your `just serve-*` command. Use `ps -u "$USER" -o pid,ppid,tty,args --forest` to verify the process tree and model. If you cannot distinguish your server from another run, stop here.

Send `kill -TERM <pid>` to that Python process. Stopping only the launcher or the optional Rust listener can leave `EngineCore` holding the N300. The server aborts its requests and gives `EngineCore` up to `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS`, 120 s by default, to close the mesh. Wait that long, then verify that the server's workers have exited and the port and card are free.

Ctrl-C in the launch terminal signals every process in the group at once, so `EngineCore` may exit before it closes the mesh. The card stays usable afterwards. Use SIGTERM when you need the close.

## Checking speculative decoding

- Report acceptance by draft position, as the share of drafts accepted when all earlier ones were. One average hides a drafter that fails from the second draft on.
- Compare the drafter's probability of its drafts with the share that the target accepts. If the drafter claims much more, compare its distributions with a reference drafter at the same positions. Test the target separately by scoring the same tokens in a prefill pass.
- If a later stage corrects the drafter's scores, check that its candidates contain the tokens that the correction favors. On Inkling 2 Mini, [adding likely successors](../experiments/2026-12-17-inkling2-decode.md#the-drafts-that-survive) of the previous token raised output from 98 to 120 tokens per second.
- Exercise every sampling path of the server, including log probabilities, penalties and structured output. They can read logits that greedy or on-device sampling never returns. Compare the width of those logits with the vocabulary size that the server expects.

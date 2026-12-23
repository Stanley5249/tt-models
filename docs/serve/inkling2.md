# Serving Inkling 2 Mini on an N300d

Follow the [quick start](../../README.md#quick-start) to download the pinned checkpoint. Choose one server command.

    just serve-inkling2    # 4 requests at once, each with a context of up to 256K
    just serve-inkling2 1  # 1 request at once

The first start packs weights into `~/.cache/tt-models/` and takes a few minutes. Later starts take about 30 seconds. [Stop the server](README.md#stopping-the-server) before switching configurations.

The server exits when the device makes no progress for 30 seconds. We saw this twice and [fixed a likely cause](../experiments/2026-12-20-multicast-hang.md). After the server exits, check that the card is idle before running `tt-smi -r` and restarting. `DEVICE_TIMEOUT` changes the limit.

## Choose a number of requests

The [recipe](../../justfile) takes the number of concurrent requests first, up to 16. All requests share a KV cache of about 359K tokens. One request can use the model's whole context of 262,144 tokens if the others leave enough room. vLLM preempts requests when the cache fills.

| Running requests | Rows per step        | Time of a step | Per request | All together |
| ---------------: | -------------------- | -------------: | ----------: | -----------: |
|                1 | Up to 8, so 7 drafts |    22 to 32 ms |    92 tok/s |     90 tok/s |
|                2 | Up to 8 each         |          49 ms |    59 tok/s |    114 tok/s |
|             3, 4 | 4 each, so 3 drafts  |          54 ms |    43 tok/s |    162 tok/s |
|           5 to 8 | 1 each, no drafts    |          43 ms |    23 tok/s |    180 tok/s |
|          9 to 16 | 1 each, no drafts    |          67 ms |    15 tok/s |    234 tok/s |

The step times hold at a few hundred tokens of context, and [longer contexts](#limits) take longer. The speeds are for 1, 2, 4, 8 and 16 requests that write different programs. [Agents reach more](../experiments/2026-12-17-inkling2-serving.md#live-pi-agents) with one request, because their text is easier to draft. Four suit coding agents: eight halve the speed of each and add only 11% to the total.

## Run a coding agent

Run `pi --agent-dir scripts/serve/pi --model tt-vllm/inkling2` as described in [Run a coding agent](../../README.md#run-a-coding-agent).

Pi sends its thinking level as the chat template's `reasoning_effort`, which the template turns into a number from 0 to 0.99. The model may still think for a few sentences at `none`. Leave room for that when you limit the output of a request.

The recipe sets `top_k` to 64, because the device returns the 64 largest logits of each row. The checkpoint's default temperature is 1. Logprobs, penalties, structured output and larger top-k values need all logits, so they take a slower step and vLLM's sampler.

To see how well agents do, give them small repositories with a bug or a missing feature. [pi_tasks.py](../../scripts/serve/pi_tasks.py) starts a fresh Pi for each of six [tasks](../../scripts/serve/tasks), then runs checks that the agent never saw. It needs `bwrap`, because the agents run any command the model writes.

    pixi run python scripts/serve/pi_tasks.py --agents 1 --repeat 2 --thinking medium --out /tmp/tt-models/serve/pi-tasks

## Checking a change

[Stop any manual server](README.md#stopping-the-server). Compute the [reference logits](../../scripts/accuracy/inkling2_kl.py) once on the CPU, which takes about 20 minutes. Then compare the device with them.

    pixi run python scripts/accuracy/inkling2_kl.py reference /tmp/tt-models/inkling2-kl.pt
    pixi run python scripts/accuracy/inkling2_kl.py device /tmp/tt-models/inkling2-kl.pt --lanes 1 --rows 8

Run the device tests and, with a server, the request checks and the quality benchmark.

    pixi run pytest -m device -k inkling2
    pixi run pytest -m "server and not small_pool" --serve-model inkling2
    pixi run python scripts/serve/quality.py --model inkling2 --out /tmp/tt-models/quality/inkling2.json

A change that moves data and leaves the math alone must keep every output bit. The validation suite does not cover this model yet.

## Architecture

[reference.py](../../src/tt_models/models/inkling2/reference.py) holds the model in plain PyTorch and explains its parts. [tenstorrent.py](../../src/tt_models/models/inkling2/tenstorrent.py) connects the device model to vLLM.

### Layers and visits

The checkpoint has 24 layers. Layers 6 to 17 run three times, so a token makes 48 visits. Every sublayer picks its input from the outputs of earlier sublayers, weighted by a small attention over them. In the second and third pass it can also pick from the pass before.

```
layers 0-5 ──> layers 6-17 ──> layers 18-23 ──> head
                ^         |
                +-- x 3 --+
```

Each visit runs attention, a mixture of 128 experts and short convolutions. Both chips hold half of the attention heads and half of every expert, and they add their halves over Ethernet.

### Steps and passes

`engine.py` reads prompts in passes of up to 512 rows and writes replies in steps of up to 16 rows. Both are recorded traces. The last token of a prompt goes through a step, so all sampling happens in one place.

A lane keeps the state of one running request. The keys, the values and the inputs of the convolutions are stored by position. A step that verified wrong drafts needs no repair, because the next step overwrites their positions.

### Drafts

The checkpoint comes with a drafter of three dense layers. It reads four features of the target and proposes seven tokens at once. A recurrent net on the host then corrects them from left to right, because the block alone does not know which token precedes a draft.

The host cannot score 200,000 tokens for every draft. It looks at 64 tokens from the block's head and at 128 likely successors of the draft before. [Without the successors](../experiments/2026-12-17-inkling2-decode.md#the-drafts-that-survive) the right token was often missing.

Drafting stops when the chance that all drafts so far are right falls below 0.2. Each row adds 1.4 to 1.9 ms to a step, because it selects experts that no other row reads. The sampler accepts or rejects drafts [as for Qwen4](qwen4.md#mtp), so the text follows the target's distribution.

### Prefix reuse

vLLM's prefix cache holds keys and values, but not the inputs of the convolutions. The engine keeps snapshots of those on the device, one per 512 tokens of a prompt. A request starts at the last cached block that has a snapshot. `snapshots` under `additional_config.tenstorrent` sets their number, 128 by default and 2.2 MB per chip each.

### Precision

Routed experts are BFP4. The checkpoint stores most of them in a 4-bit float format, and BFP4 adds an error of 11% of their norm. Projections, the head and the KV cache are BFP8. The [serving record](../experiments/2026-12-17-inkling2-serving.md#quality) shows what this costs.

## Limits

- Decode gets slower with context, because the global layers read all earlier keys.

  | Context | Prefill so far | Step of 8 rows | Drafter |
  | ------: | -------------: | -------------: | ------: |
  |      4K |          2.5 s |        31.5 ms |  5.0 ms |
  |     32K |           22 s |        33.4 ms |  4.8 ms |
  |     64K |           47 s |        35.2 ms |  5.4 ms |
  |    128K |          106 s |        40.0 ms |  5.9 ms |
  |    192K |          179 s |        45.2 ms |  6.5 ms |
  |    252K |          258 s |        49.5 ms |  7.1 ms |

- Prefill runs one request at a time, in chunks of 1,024 tokens. Other requests decode one step after each chunk.
- The weights of the experts limit a step. A visit reads [about 24 experts for five rows](../experiments/2026-12-17-inkling2-decode.md#what-limits-a-step-now).
- Greedy text can change when a prefix comes from the cache or when other requests run. The model [amplifies rounding](../experiments/2026-12-17-inkling2-serving.md#the-model-amplifies-rounding).
- Images and audio are not supported.

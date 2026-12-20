# Model integration on N300, December 20

The [integrated models] passed the [validation suite] on the second full Qwen4 run. Use this build as a correctness reference. The first run stalled, and we still need a live device capture to explain why.

Both sides of the integration checks used TTNN 0.83.0+conda.2 and the [same runner]. The baselines loaded the runner from source through `PYTHONPATH`. The integrated build used the package pinned in Pixi.

## Model checks

- Qwen4-35B-A3B, full suite against [the Qwen4 baseline]. The maximum KL divergence from the baseline device logits was zero on both short and long inputs. Quality scores matched, all six sessions replayed, and both builds retrieved 48 facts and six chains from the 159,066-token prompt. Two baseline serving checks failed offline because the model card lookup tried to read an unavailable Gemma QAT README. All six checks passed on the integrated build.
- Gemma 4, quick suite against [the Gemma baseline]. Both runs used the original BF16 `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. The per-position KL values matched, as did the decoded tokens for batches of one and four. A build ran alongside the baseline, so these timings cannot establish a speedup.
- Inkling 2 Mini, one lane and eight rows. Across 1,536 tokens each, `pi-explain`, `pi-feature`, `pi-fix-bug` and `docs` gave mean KL values of 0.25538, 0.31141, 0.35614 and 0.02101. These compare the device with the reference model. We did not run a second build for a paired comparison.

All three models also passed both Pi serving checks with thinking enabled and disabled.

## Where Qwen4 stalled

During four concurrent Qwen4 math requests, the engine stopped making progress. The Python stack showed a wait for candidate scores in `ttnn.to_torch`. When the next tests opened the card, they timed out waiting for the Ethernet heartbeat at `e8-6`. The stack identifies where the host waited. It cannot identify the failing operation.

By the time we collected diagnostics the server had exited. We reset the idle card with `tt-smi -r`. All 76 device tests passed, then the full suite passed with a 90-second dispatch timeout and a diagnostic hook. A repeat should capture both chips while the process is alive, before stopping the server or resetting the card.

## Where Inkling stopped

With four requests running and recording off, Inkling 2 Mini stopped before the second chip could compute its share of the expert output. The server timed out after 30 seconds. This time both chips answered the debugger. In the [earlier hang](2026-12-17-inkling2-serving.md#one-hang-that-we-cannot-explain) the second chip did not answer, so we cannot establish a common cause.

On chip 1, all 42 [writers](../../src/tt_models/common/ops/kernels/ff_writer.cpp) waited for `x_ready`. The [hub](../../src/tt_models/common/ops/kernels/ff_hub.cpp) had queued the input and its ready signal and was waiting for results from those same workers. The [gateway](../../src/tt_models/common/ops/kernels/gateway_direct.cpp) was still looking for a local result to send to chip 0. The first visible failure was inside chip 1, before that exchange.

`check_noc_status` reported these NoC 1 counters on the hub at logical core (3, 4).

| Counter                |   Hardware | Firmware expected | Missing |
| ---------------------- | ---------: | ----------------: | ------: |
| Non-posted writes sent |  324696629 |         324696631 |       2 |
| Write acknowledgements | 2927521505 |        2927521599 |      94 |

The compiled hub sends 16 rows of 2,304 BF16 values in nine 8 KiB packets, then a four-byte signal. Each multicast expects [47 acknowledgements](../../src/tt_models/common/ops/placement.py). The gap fits the last data packet and the signal. The counters cannot identify the packets or explain why transmission stopped. The dispatch cores on both chips also showed 64 outstanding acknowledgements each, so that observation alone cannot locate the fault.

On N300 with TTNN `0.83.0+flight.543e3b9401`, we replayed the expert operation from layer 0 of `thinkingmachines/Inkling-2-Mini@5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` with fixed random inputs and eight experts per row. The hub disassembly matched the stalled build. All 204,800 calls finished. Every 1,024 calls we compared both chips with the untraced output and found no differences. This isolated test omits the traffic and changing routes of four live requests.

For a repeat, capture the stacks and NoC counters while the server is alive. Read NoC 1 command buffers 0 and 2 on the hub twice, including their busy bits, destinations and lengths. This can distinguish a pending data write and signal from a signal that left the hub but never woke a worker. Qwen4 uses the same hub with a different worker layout. Its host stack alone cannot establish that it hit this failure.

[integrated models]: https://github.com/Stanley5249/tt-models/commit/6adf9dda621d7b0f3eb26a765156293517ccdc7c
[validation suite]: 2026-12-13-validation-suite.md
[same runner]: https://github.com/Stanley5249/vllm-tenstorrent/commit/22a10bd39033200f211cc6dd7d9d557e66be691e
[the Qwen4 baseline]: https://github.com/Stanley5249/tt-models/commit/5adcd5e3e508bf6f94c4e4cfd08bbf7015566a49
[the Gemma baseline]: https://github.com/Stanley5249/tt-models/commit/b9436e21cb7b0299e419438688bb56f404561456

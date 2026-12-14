# Pi tool calls with Gemma 4 on the Tenstorrent N300

On 2026-11-19, Pi completed the file editing task through `tt-vllm/gemma4` after a card reset. The test used [a527dad](https://github.com/Stanley5249/tt-models/commit/a527dad924d1b7d8270fba4bd9169524a9e0b836) with the changes to `pixi.toml` already in the working tree.

## What Pi did

Pi read a random value from a temporary file, edited another file and ran a verification script with Bash. All four tool calls succeeded, in order: `read`, `read`, `edit`, `bash`. An independent file comparison passed, and Pi's final answer matched the script's output. Pi received five nonempty thinking blocks. All five chat requests returned HTTP 200.

The original test assertion failed because it allowed only one `read`. A review of the same events confirmed that the extra read still met the task requirements.

## Server startup and recovery

The first startup stalled while device 0 initialized its ARC firmware. The API was still unavailable after more than 130 seconds. After approval, the test processes were stopped and the card was reset with `tt-smi --offline --reset /dev/tenstorrent/0`. Stopping the processes caused the `KeyboardInterrupt: terminated` at the end of the first log. The cause of the firmware stall remained unknown.

After a restart with the same settings, `/v1/models` listed `gemma4` with a context limit of 32,768 tokens. The retry log contained no HTTP 4xx or 5xx responses and no tracebacks.

## Warnings and open questions

The [trace investigation](../2026-11-21-trace-safety.md) later explained how replay could overwrite buffers. The cause of the startup hang remained unknown.

Startup warnings covered a fallback in motherboard detection, missing PGD, a failed attempt to change thread priority, a custom scheduler, disabled Inductor and checkpoint settings that overrode the default sampling parameters.

### Warmup

HiFi4 with FP32 accumulation triggered one precision warning. The Pi task did not test numerical accuracy. To investigate, identify the operation that used those settings. Run the operation with HiFi4 and HiFi3 on the same input and compare both outputs with the reference output.

A device buffer allocation while tracing was active triggered one warning about a possible overwrite. The run did not establish whether the buffer stayed allocated across trace replays. The trace allocation tracker can check the buffer's lifetime.

### Inference

Semaphore allocations fell back to regular L1 memory 10 times. One warning reported a suboptimal fabric packet size. The log showed no L1 allocation failures.

In `v0.81.1-conda.8`, the all-gather operation prefers `L1_SMALL` when its bank size is nonzero. The TT plugin can pass `tt.l1_small_size`. The run did not compare settings for that parameter.

### Shutdown

The process manager logged that it would force cleanup of EngineCore. Shutdown completed. The logs did not establish a link between cleanup and the ARC stall. If the stall recurs, keep the logs for both the preceding shutdown and the next startup.

## Gemma 4 adapter limits at the time

The TT plugin used the local adapter's [capability flags][capabilities] to disable chunked prefill, prefix caching and asynchronous decode.

**Chunked prefill.** Prefill processes the prompt before the model generates a response. The adapter's [`prefill_forward()`][prefill] rejected any nonzero `start_pos`, so processing could not resume partway through a prompt. With chunking disabled, the TT plugin raised `max_num_batched_tokens` from 2,048 to 32,768.

**Prefix caching.** Reusing a shared prompt prefix across requests requires restoring the keys and values (KV) that attention layers store for earlier tokens. vLLM managed the KV cache in pages for the five global attention layers. The other 25 layers used a sliding window over recent tokens. Each request slot held those layers' KV entries in a circular buffer, and the adapter could not restore that state across requests.

Before enabling prefix caching, compare the next-token scores (logits) for the same prompt processed in one pass and in chunks. Check that the scores agree within tolerance. Use prompts that cross both sliding window and KV page boundaries.

**Asynchronous decode.** During decode, the model generates one token at a time. The adapter used the older interface for updating decode inputs. The run used synchronous scheduling, so decode steps did not overlap.

**Sampling.** With `supports_sample_on_device=True`, the plugin called the adapter's top-k sampler on the host. The sampler chose among the highest-scoring tokens, with `max_device_top_k` set to 1,024. The adapter declared no support for applying penalties or grammar constraints on the device.

[capabilities]: https://github.com/Stanley5249/tt-models/blob/a527dad924d1b7d8270fba4bd9169524a9e0b836/gemma4_tt/vllm_model.py#L70
[prefill]: https://github.com/Stanley5249/tt-models/blob/a527dad924d1b7d8270fba4bd9169524a9e0b836/gemma4_tt/vllm_model.py#L130

## How to repeat the check

Use the historical checkout and local settings described above. Run `pixi run --locked serve-gemma4` and wait for `http://127.0.0.1:8000/v1/models` to list `gemma4`. Pass the file task as the prompt after `-p` in the following command.

```sh
pi --offline --no-session --model tt-vllm/gemma4 --tools read,edit,bash --mode json -p "<task>"
```

Check the relative order and results of the tool calls. Allow extra successful reads. Compare the files independently and check Pi's answer against the script's output.

The tool task did not reproduce the earlier `finish_reason: length`. Test output length separately with a request for a long response. Record the generation token limit, actual token usage and stop reason.

Cleanup stopped the test server, freed port 8000 and removed the temporary test files. The code and model settings stayed unchanged throughout the test.

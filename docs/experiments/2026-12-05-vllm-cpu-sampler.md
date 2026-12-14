# Why vllm-tenstorrent kept its host sampler

The [backend](2026-12-05-vllm-tenstorrent-backend.md) used a Torch sampler and `VLLM_TARGET_DEVICE=empty`. Upstream sampling required Triton or CPU C++ operations. The CPU build matched probabilities in all nine standard cases. We kept our sampler to avoid tying the runner to upstream state.

2026-12-05. vLLM d865a2 built with `VLLM_TARGET_DEVICE=cpu`, conda-forge GCC 13.4 (GCC 11 failed), in a scratch environment next to vllm-tenstorrent 880b05. `compare_samplers.py` (a patch in the data folder) registers `TTPlatform`, loads the CPU kernels by hand, and runs the same logits through `vllm_tenstorrent.sampler.sample` and through upstream's `CPUSampler` with `CPURequestState`, `InputBatch.make_dummy` and `CPUStructuredOutputsWorker`. It covers nine cases at 1, 4 and 16 rows over Gemma's 262,144-token vocabulary, and three edge cases. Times are medians on one thread, taken while other jobs compiled, so they only compare the two samplers.

## One-thread timing and probability checks

| Cost | Empty build | CPU build |
| --- | --- | --- |
| Build time | 2.5 min | 9.4 min |
| Wheel, installed | 152 MB | 64 MB wheel, 229 MB installed |
| Extra dependencies | - | intel-openmp, numba, torchcodec |
| Platform selection | `TTPlatform` | `TTPlatform` only while `VLLM_TARGET_DEVICE` is unset at runtime; set to `cpu`, `CpuPlatform` wins |
| CPU kernels | - | `CpuPlatform.import_kernels()` called by hand |
| Rust frontend | builds | builds |

All nine cases gave the same probabilities after processing (largest difference 0.0). Neither sampler is faster overall at 16 rows: upstream took 40 against 71 ms with penalties and 45 against 62 ms with min-p, ours 36 against 60 ms with a grammar and 4 against 8 ms with min-tokens. Top-k with top-p takes about 300 ms in both, but the device samples those rows when top-k is 64 or less. Three edge cases differed:

- With a grammar and logprobs, ours returned the logprob before the grammar mask (rank 17), upstream after it (rank 1).
- With tied logits, ours ranked the sampled token 1, upstream 2, because it counts ties.
- When a grammar allows only a stop token that min-tokens forbids, ours returned token 0 and upstream token 16. Both are arbitrary.

## Why we kept the backend sampler

`CPUSampler` keeps its state in upstream's `CPURequestState` and reads rows from the CPU runner's `InputBatch`, which have no place for device-sampled rows or for the tokens that stay on the device between steps. Reusing it means adopting those classes in `runner.py` and following their changes, which saves the 183 lines of `sampler.py` but adds a dependency on the runner internals of the fastest-moving part of vLLM.

Not adopted. vllm-tenstorrent keeps the empty build and `sampler.py`, which now matches upstream on the first two edge cases (vllm-tenstorrent edb6e4): the grammar masks the logits before the raw logprobs, and ranks count ties on the logits. Its design doc records the reasons. The runner and the scheduler subclass (299 and 110 lines) were also reviewed against upstream's MRV2 classes, and no smaller form was found: the scheduler change needs only upstream's existing chunk-alignment hook and the long-prefill threshold ([mixed steps](2026-12-05-gemma4-mixed-steps.md)).

[Saved results](2026-12-05-vllm-cpu-sampler/): [compare_samplers.patch](2026-12-05-vllm-cpu-sampler/compare_samplers.patch), which adds the script to vllm-tenstorrent at 880b05, and [samplers.jsonl](2026-12-05-vllm-cpu-sampler/samplers.jsonl) with every case and edge case.

# Gemma 4 serving before chunked prefill

These observations predate the [trace fix](../2026-11-21-trace-safety.md) and [cache changes](../2026-11-21-hybrid-kv-cache.md).

- **Prefill blocks active streams.** An 8,192-token arrival caused a **5.66-second gap** in an existing stream while the adapter spent **5.61 seconds** in synchronous prefill. The TT scheduler already alternates prefill and decode steps. Supporting continuation would let it alternate at chunk boundaries.
- **Multi-user decode needs its own optimization.** The new two-user run spent about **40 to 41 ms of each 42 ms decode step inside the model call**. Most of the steady-state penalty is in the wider decode path. The plan preserves the optimized single-row path and profiles widths two and four before choosing a fix.
- **Repeated context dominates the synthetic agentic turns.** Both coding chat turns recomputed roughly 8K prompt tokens and spent **14.7 seconds in prefill**. The earlier Pi run verified tool calling. Pi's total latency breakdown remains unmeasured.
- **Greedy repeatability needs investigation first.** Identical isolated raw-token requests produced different outputs, while the short text control matched. The evidence establishes a repeatability failure for that input. It does not establish slot corruption.

At the time of measurement, implementation had not started. The plan put correctness and lifecycle checks first, then chunked prefill and multi-row profiling. Before changing KV ownership, we planned to check whether the N300d had room for prefix caching. See the [follow-up measurements](../2026-11-21-serving-backend.md).

[Raw measurements](measurements.json) and [prefill timings](prefill-timing.log) are saved alongside the report. The server stopped and released the device. No reset or dependency update was needed.

See the [serving guide](../../serve/gemma4.md) for the current configuration.

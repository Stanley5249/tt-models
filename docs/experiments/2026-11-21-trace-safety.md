# Why identical Gemma 4 requests diverged after trace capture

Standalone runs repeated exactly, but the server could diverge at the first token. Replaying the server's allocation order exposed two buffers that a trace could overwrite.

Prefill and decode inputs dumped from the server and replayed standalone in the server's call order, on `2a525b3`. Fixes in `b82754d` and `26f078d`, each also verified on the old code. `scripts/memory_report.py` for the leak test.

A buffer allocated after capture can overlap trace intermediates. Each replay then overwrites the buffer.

- **Decode inputs and lazy constants.** Each batch size's inputs were allocated just before its own capture, and some constants (rotate_half's matrix, MoE masks) on first use. Unchanged page tables are not re-copied, so a replay could read corrupted block ids, which hung the card.
- **`ttnn.all_reduce` in prefill.** It caches 12 KB of L1 semaphores per new input shape. The first prefill of a new length after capture cached them in trace memory, and the next prefill of that length returned garbage (logits off by 28).

`_prepare_traces` allocates every batch size's inputs and runs each once before the first capture. Prefill uses decode's reduction: `all_gather_async` on semaphores allocated at load plus a local sum. Rule for new code: allocate everything a trace touches before the first capture. The prefill reduction moved decode KL by 0.036 at 3 seeds, which [matched noise](2026-11-21-matched-noise.md) traced to rounding.

We did not retain the one-off reproduction scripts.

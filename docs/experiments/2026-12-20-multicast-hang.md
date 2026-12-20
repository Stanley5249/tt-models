# Why Inkling stopped, and one multicast for all hubs

A hub sends a block to all worker cores by multicast. Our hubs started a multicast while the one before it was still moving. On Wormhole the second one can then wait forever. We reproduced this in seconds. All hubs now send through [multicast.hpp](../../src/tt_models/common/ops/kernels/multicast.hpp), which never starts one while that core's last one is still moving. Decode steps are 0.6 to 1.5% shorter, with the same output.

One N300d, TTNN `0.83.0+flight.543e3b9401` unless noted.

## The cause

A multicast reserves its path through the NoC before it leaves. A `noc_async_write_multicast` above 8 KiB splits into packets, and each packet makes its own reservation unless the call is linked. The input of an Inkling step with 16 rows is 72 KiB, so the [hub of the experts](../../src/tt_models/common/ops/kernels/ff_hub.cpp) made ten reservations in a row: nine packets and the signal.

TT-Metal's dispatcher already avoids this. It [waits for a write barrier](https://github.com/tenstorrent/tt-metal/commit/4bfb135987081451f54289cb1871b67dc0bf4283) before every multicast that is not linked to the previous one, because a reservation hung while an earlier multicast was active.

That fits the [stalled server](2026-12-20-model-integration.md#where-inkling-stopped). The last packet and the signal never left the hub, all 42 workers waited for the signal, and other traffic of the hub still moved.

## Reproduction

[stress.py](2026-12-20-multicast-hang/stress.py) repeats the 72 KiB transfer to 42 workers, which read from DRAM and L1 and write to the hub at the same time. The hub reads 16 rows from other cores after each transfer, as the hub of the experts does. Without those small reads, 47 million transfers finished, so the timing matters.

| How the hub sends                                     | Result                                   |
| ----------------------------------------------------- | ---------------------------------------- |
| Each packet reserves a path, as before                | Hung in all 8 runs, after 0.4 to 35 s    |
| One barrier between the data and the signal           | Hung in all 3 runs, after 0.4 to 13 s    |
| A barrier after every packet                          | 19 million transfers, no hang            |
| One linked transfer, the next one at once             | Hung in 2 of 3 runs, after 11 and 193 s  |
| `multicast.hpp`: one linked transfer, after a barrier | 247 million transfers in 30 min, no hang |

In a captured hang the signal was the one that did not arrive. The hub had sent it, all 42 workers still waited, and exactly its 47 acknowledgements were missing. In the server the data packet before it was stuck too.

So a transfer may make only one reservation, and the next transfer has to wait until the last one is acknowledged.

## Design

The experts need their input on every worker, and the hub is the cheapest way to get it there. Sending 72 KiB to 42 cores one by one would take about 97 us at 32 bytes per cycle, and one multicast takes a few. So we kept the hubs and removed the overlap:

- `multicast_block` links all packets and the signal into one transfer. TTNN's own `SenderPipe` ends its linked data with the signal in the same way.
- It waits for the previous transfer first. The data usually arrived long before, so the wait costs nothing that we could measure (14.33 against 14.29 us for two transfers).
- A host test fails when a kernel multicasts in any other way.

A linked transfer is also faster, probably because it waits for one reservation instead of ten. The transfer in the stress program and its answer take 6.5 us instead of 11.9.

On Wormhole the NoC can still read a block after `noc_async_writes_flushed` returns, which TTNN [found in its matmul](https://github.com/tenstorrent/tt-metal/commit/f72233b1deb41ba959d91d16c7f63aed303bff36). Two hubs freed their block after a flush, the [norm rounds](../../src/tt_models/common/ops/kernels/tail.hpp) and the [Qwen4 reducer](../../src/tt_models/models/qwen4/ops/kernels/hyper_reduce.cpp). Both now wait for the acknowledgements. Writers that send to one core still use the flush. We have not seen them fail.

## Real models

Steps on the same inputs, measured with `tt-warm compare`. The output was the same in every case.

| Step                                 |   Before |   Change |
| ------------------------------------ | -------: | -------: |
| Inkling 2 Mini, 1 request of 8 rows  | 31.36 ms | -0.19 ms |
| Inkling 2 Mini, 4 requests of 4 rows | 51.02 ms | -0.59 ms |
| Qwen4, 1 request of 4 rows           | 18.67 ms | -0.17 ms |
| Gemma 4, 1 row                       |  9.26 ms | -0.09 ms |
| Gemma 4, 4 rows                      | 13.48 ms | -0.20 ms |

The Inkling rows are the traced part of the step on chip 0. The others are whole steps.

These checks passed. Only the full Qwen4 suite ran before the two hubs waited for acknowledgements. The rest ran on the final code:

- Qwen4, full suite: device logits identical to the baseline, quality and retrieval scores equal, replays as fast or up to 2% faster.
- Qwen4 and Gemma 4, quick suites: identical logits, KL rows and decoded tokens.
- Inkling 2 Mini server, four requests at a time for 10 min: 23 rounds of 16 requests with identical text.
- All 76 device tests.

## What remains open

- The server hung once in several hours, so a server run without a hang proves little. The stress program shows that the old transfer can hang and the new one did not. The counters of the stalled server match, but we could not watch that hang happen again.
- We cannot tell whether the [first Inkling hang](2026-12-17-inkling2-serving.md#one-hang-that-we-cannot-explain), the [Qwen4 stall](2026-12-20-model-integration.md#where-qwen4-stalled) or the [stalls with 32 rows of Gemma 4](2026-11-29-gemma4-integration.md) had this cause. All of them ran hubs with the old multicast.

// One core sends a block to the whole grid, followed by the signal that it has arrived.
//
// A multicast reserves its path through the NoC first. On Wormhole that reservation can wait forever when an earlier
// multicast of the same core is still moving, and then nothing else of that core's multicasts leaves. A plain
// `noc_async_write_multicast` of more than 8 KiB already does this to itself, because every packet reserves a path.
// So each transfer takes one reservation for all of its packets and the signal, and starts when the one before it has
// been acknowledged. One reservation is also faster. Send every multicast through this function.
#pragma once
#include "api/dataflow/dataflow_api.h"

struct MulticastGrid {
    uint32_t x0, y0, x1, y1;  // in the order of the sender's NoC
    uint32_t dests;           // cores in the rectangle other than the sender
};

// Copies `bytes` at `src` to `dst` on every core, then sets their semaphore `sem` (an address) to `value`. Only one core
// at a time may send. Wait for `noc_async_write_barrier` before the block or the semaphore of the sender changes: on
// Wormhole the NoC may still read them when `noc_async_writes_flushed` returns.
FORCE_INLINE void multicast_block(
    const MulticastGrid& grid, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t sem, uint32_t value) {
    noc_async_write_barrier();
    noc_async_write_multicast(
        src, get_noc_multicast_addr(grid.x0, grid.y0, grid.x1, grid.y1, dst), bytes, grid.dests, /*linked=*/true);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = value;
    noc_semaphore_set_multicast(sem, get_noc_multicast_addr(grid.x0, grid.y0, grid.x1, grid.y1, sem), grid.dests);
}

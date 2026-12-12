// Prefetcher: hands the slots of one DRAM bank to its workers as their rings have room.
#include "api/dataflow/dataflow_api.h"
#include "prefetch_common.hpp"

constexpr uint32_t DEPTH = 2;

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t ring = get_arg_val<uint32_t>(1);
    const uint32_t arrived = get_arg_val<uint32_t>(2);
    volatile tt_l1_ptr uint32_t* freed[WORKERS];
    uint32_t x[WORKERS], y[WORKERS], sent[WORKERS];
    uint32_t arg = 3;
    for (uint32_t w = 0; w < WORKERS; ++w) {
        freed[w] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(arg++));
        sent[w] = 0;
    }
    for (uint32_t w = 0; w < WORKERS; ++w) {
        x[w] = get_arg_val<uint32_t>(arg++);
        y[w] = get_arg_val<uint32_t>(arg++);
    }
    uint32_t to[DEPTH];
    uint32_t issued = 0, done = 0;
    auto retire = [&]() {
        noc_async_write_barrier_with_trid(1 + done % DEPTH);
        noc_semaphore_inc(get_noc_addr(x[to[done % DEPTH]], y[to[done % DEPTH]], arrived), 1);
        cb_pop_front(CB_SLOTS, SLOT);
        ++done;
    };
    const uint32_t limit = get_local_cb_interface(CB_SLOTS).fifo_limit;
    const uint32_t size = get_local_cb_interface(CB_SLOTS).fifo_size;
    for_each_slot(bank, arg, [&](uint32_t w, uint32_t, uint32_t tiles) {
        while (sent[w] - *freed[w] >= RING_SLOTS) {  // the workers see what is in flight before this waits
            if (issued != done) {
                retire();
            }
        }
        if (issued - done == DEPTH) {
            retire();
        }
        cb_wait_front(CB_SLOTS, (issued - done + 1) * SLOT);
        uint32_t src = get_read_ptr(CB_SLOTS) + (issued - done) * SLOT_BYTES;
        if (src >= limit) {
            src -= size;
        }
        noc_async_write_set_trid(1 + issued % DEPTH);
        noc_async_write(
            src, get_noc_addr(x[w], y[w], ring + (sent[w] % RING_SLOTS) * SLOT_BYTES), tiles * W_TILE);
        to[issued % DEPTH] = w;
        ++issued;
        ++sent[w];
    });
    while (issued != done) {
        retire();
    }
    noc_async_write_set_trid(0);
    noc_async_atomic_barrier();
    for (uint32_t w = 0; w < WORKERS; ++w) {
        while (*freed[w] != sent[w]) {
            invalidate_l1_cache();
        }
        *freed[w] = 0;
    }
}

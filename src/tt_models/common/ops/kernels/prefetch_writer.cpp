// Prefetcher: hands the slots of one DRAM bank to its workers as their rings have room. With GUESS_K it also hands them
// the units of guessed experts (ops/guess.py), whenever one has arrived.
#include "api/dataflow/dataflow_api.h"
#include "prefetch_common.hpp"

constexpr uint32_t DEPTH = 2;

#ifdef GUESS_K
struct UnitWrites {
    static constexpr uint32_t TRID = 1 + DEPTH;
    uint32_t held;     // the slots of a worker
    uint32_t arrived;  // the semaphore of a worker that counts them
    const uint32_t* x;
    const uint32_t* y;
    uint32_t to = 0;
    bool writing = false, ended = false;

    // Starts the next write, or completes the one in flight, without waiting for either.
    void poll() {
        if (writing) {
            if (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, TRID)) {
                return;
            }
            noc_semaphore_inc(get_noc_addr(x[to], y[to], arrived), 1);
            cb_pop_front(CB_UNITS, 1);
            writing = false;
        }
        if (ended || !cb_pages_available_at_front(CB_NUMBER, 1)) {
            return;
        }
        const uint32_t number = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_NUMBER));
        cb_pop_front(CB_NUMBER, 1);
        if (number == END) {
            ended = true;
            return;
        }
        cb_wait_front(CB_UNITS, 1);
        const uint32_t unit = number / HELD_PARTS;
        to = unit % WORKERS;
        noc_async_write_set_trid(TRID);
        const uint32_t at = held + unit / WORKERS * HELD_BYTES + number % HELD_PARTS * PART_BYTES;
        noc_async_write(get_read_ptr(CB_UNITS), get_noc_addr(x[to], y[to], at), PART_BYTES);
        writing = true;
    }

    void finish() {
        while (writing || !ended) {
            invalidate_l1_cache();
            poll();
        }
    }
};
#endif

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
#ifdef GUESS_K
    const uint32_t tail = arg + 2 * ITEMS;
    UnitWrites guessed{get_arg_val<uint32_t>(tail), get_arg_val<uint32_t>(tail + 1), x, y};
    const auto poll = [&]() {
        invalidate_l1_cache();
        guessed.poll();
    };
#else
    const auto poll = []() {};
#endif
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
        poll();
        while (sent[w] - *freed[w] >= RING_SLOTS) {  // the workers see what is in flight before this waits
            if (issued != done) {
                retire();
            }
            poll();
        }
        if (issued - done == DEPTH) {
            retire();
        }
        while (!cb_pages_available_at_front(CB_SLOTS, (issued - done + 1) * SLOT)) {
            poll();
        }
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
#ifdef GUESS_K
    guessed.finish();
#endif
    noc_async_write_set_trid(0);
    noc_async_atomic_barrier();
    for (uint32_t w = 0; w < WORKERS; ++w) {
        while (*freed[w] != sent[w]) {
            invalidate_l1_cache();
        }
        *freed[w] = 0;
    }
}

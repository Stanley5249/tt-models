// Weight reads that overlap, because a DRAM bank that waits for the next request loses bandwidth.
#pragma once
#include "api/dataflow/dataflow_api.h"

// Up to DEPTH reads in flight into two circular buffers, published in order.
template <uint32_t CB_A, uint32_t CB_B, uint32_t TILE_BYTES, uint32_t DEPTH = 3>
struct WeightReads {
    static_assert(DEPTH <= 15);  // each read has a transaction id of its own
    struct Read {
        uint32_t cb, tiles, trid;
    };
    Read queue[DEPTH];
    uint32_t limit = DEPTH;  // a core may use fewer
    uint32_t head = 0, n = 0, next_trid = 1;
    uint32_t pending[2] = {0, 0};  // tiles in flight to each buffer

    static uint32_t which(uint32_t cb) { return cb == CB_A ? 0 : 1; }

    void retire() {
        const Read& r = queue[head];
        noc_async_read_barrier_with_trid(r.trid);
        cb_push_back(r.cb, r.tiles);
        pending[which(r.cb)] -= r.tiles;
        head = (head + 1) % DEPTH;
        --n;
    }
    void retire_all() {
        while (n > 0) {
            retire();
        }
        noc_async_read_set_trid(0);
    }
    // Waits for room in another buffer. The compute kernel may need the reads in flight before it makes some.
    void reserve(uint32_t cb, uint32_t pages) {
        while (!cb_pages_reservable_at_back(cb, pages)) {
            if (n > 0) {
                retire();
            }
        }
    }
    void issue(uint32_t cb, uint32_t tiles, uint32_t bytes, uint64_t src) {
        // room for this read behind the ones in flight; finished reads make the compute kernel free some
        while (n == limit || !cb_pages_reservable_at_back(cb, pending[which(cb)] + tiles)) {
            if (n > 0) {
                retire();
            }
        }
        uint32_t dst = get_write_ptr(cb) + pending[which(cb)] * TILE_BYTES;
        if (dst >= get_local_cb_interface(cb).fifo_limit) {
            dst -= get_local_cb_interface(cb).fifo_size;
        }
        noc_async_read_set_trid(next_trid);
        noc_async_read(src, dst, bytes);
        queue[(head + n) % DEPTH] = {cb, tiles, next_trid};
        ++n;
        pending[which(cb)] += tiles;
        next_trid = next_trid == DEPTH ? 1 : next_trid + 1;
    }
};

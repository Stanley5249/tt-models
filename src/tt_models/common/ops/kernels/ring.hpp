// Worker side of the prefetched weights (ops/prefetch.py): gives the slots that arrive in the ring to
// circular buffers that lie on the ring, and returns the slots that the compute kernel has freed.
#pragma once

constexpr uint32_t RING_SLOT = 24;  // tiles

struct Ring {
    volatile tt_l1_ptr uint32_t* arrived;  // slots of this step that have arrived
    uint64_t freed;                        // at the prefetcher: slots of this step that were freed
    uint32_t total;                        // slots of the whole step
    uint32_t used;                         // slots before the next buffer's

    // Passes `slots` slots through `cb`.
    void feed(uint32_t cb, uint32_t slots) {
        const uint16_t acked0 = *get_cb_tiles_acked_ptr(cb);
        uint32_t pushed = 0, credited = 0;
        while (credited < slots) {
            invalidate_l1_cache();
            if (pushed < slots && *arrived >= used + pushed + 1) {
                cb_push_back(cb, RING_SLOT);
                ++pushed;
            }
            const uint32_t acked = uint16_t(uint16_t(*get_cb_tiles_acked_ptr(cb)) - acked0) / RING_SLOT;
            if (acked > credited) {
                if (used + acked == total) {  // the next step starts from zero
                    noc_semaphore_set(arrived, 0);
                }
                noc_semaphore_inc(freed, acked - credited);
                credited = acked;
            }
        }
        used += slots;
    }
};

// While this exists, the prefetcher issues no more reads from the DRAM bank of this worker. A read it has
// issued before it sees the claim still completes, so this is about speed only.
struct DramClaim {
    uint64_t busy;

    explicit DramClaim(uint32_t arg) :
        busy(get_noc_addr(get_arg_val<uint32_t>(arg), get_arg_val<uint32_t>(arg + 1), get_arg_val<uint32_t>(arg + 2))) {
        noc_semaphore_inc(busy, 1);
    }
    ~DramClaim() {
        noc_semaphore_inc(busy, uint32_t(-1));
        noc_async_atomic_barrier();
    }
};

FORCE_INLINE Ring make_ring(uint32_t arg) {
    return Ring{
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(arg)),
        get_noc_addr(get_arg_val<uint32_t>(arg + 1), get_arg_val<uint32_t>(arg + 2), get_arg_val<uint32_t>(arg + 3)),
        get_arg_val<uint32_t>(arg + 4),
        get_arg_val<uint32_t>(arg + 5)};
}

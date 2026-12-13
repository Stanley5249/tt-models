// Prefetcher: reads the slots of one DRAM bank, with some reads in flight.
#include "api/dataflow/dataflow_api.h"
#include "prefetch_common.hpp"

constexpr uint32_t DEPTH = 2;  // few, so that a claimed bank is soon free

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* busy =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(1));
    uint32_t issued = 0, done = 0;
    auto retire = [&]() {
        noc_async_read_barrier_with_trid(1 + done % DEPTH);
        cb_push_back(CB_SLOTS, SLOT);
        ++done;
    };
    const uint32_t limit = get_local_cb_interface(CB_SLOTS).fifo_limit;
    const uint32_t size = get_local_cb_interface(CB_SLOTS).fifo_size;
    for_each_slot(bank, 2, [&](uint32_t, uint32_t addr, uint32_t tiles) {
        while (issued - done == DEPTH || !cb_pages_reservable_at_back(CB_SLOTS, (issued - done + 1) * SLOT)) {
            if (issued != done) {
                retire();
            }
        }
        while (*busy != 0) {
            if (issued != done) {
                retire();
            }
            invalidate_l1_cache();
        }
        uint32_t dst = get_write_ptr(CB_SLOTS) + (issued - done) * SLOT_BYTES;
        if (dst >= limit) {
            dst -= size;
        }
        noc_async_read_set_trid(1 + issued % DEPTH);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, addr), dst, tiles * W_TILE);
        ++issued;
    });
    while (issued != done) {
        retire();
    }
    noc_async_read_set_trid(0);
}

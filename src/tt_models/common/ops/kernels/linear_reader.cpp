// Worker: streams its weight blocks from its DRAM bank, with one read always in flight ahead.
#include "api/dataflow/dataflow_api.h"
#include "linear_common.hpp"

void kernel_main() {
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t q = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    constexpr uint32_t chunk_bytes = CHUNK_T * W_TILE;
    constexpr uint32_t chunks = K_T / CHUNK;

    uint32_t pending = 0;  // transaction id of the read that is not pushed yet
    uint32_t trid = 1;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t block = q + i * STRIDE;
        uint64_t src = get_noc_addr_from_bank_id<true>(bank, w_addr + (block / BANKS) * BLOCK_T * W_TILE);
        for (uint32_t c = 0; c < chunks; ++c, src += chunk_bytes) {
            // room for this chunk behind the pending one
            cb_reserve_back(CB_W, pending ? 2 * CHUNK_T : CHUNK_T);
            uint32_t dst = get_write_ptr(CB_W) + (pending ? chunk_bytes : 0);
            const uint32_t limit = get_local_cb_interface(CB_W).fifo_limit;
            if (dst >= limit) {
                dst -= get_local_cb_interface(CB_W).fifo_size;
            }
            noc_async_read_set_trid(trid);
            noc_async_read(src, dst, chunk_bytes);
            if (pending) {
                noc_async_read_barrier_with_trid(pending);
                cb_push_back(CB_W, CHUNK_T);
            }
            pending = trid;
            trid = trid == 1 ? 2 : 1;
        }
    }
    if (pending) {
        noc_async_read_barrier_with_trid(pending);
        cb_push_back(CB_W, CHUNK_T);
    }
    noc_async_read_set_trid(0);
}

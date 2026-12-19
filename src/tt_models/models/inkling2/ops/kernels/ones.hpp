// A tile with ones in column 0. A matmul with it sums up rows.
#pragma once
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void push_ones(uint32_t cb) {
    cb_reserve_back(cb, 1);
    const uint32_t ones = get_write_ptr(cb);
    for (uint32_t done = 0; done < 2048; done += MEM_ZEROS_SIZE) {
        noc_async_read(
            get_noc_addr(MEM_ZEROS_BASE), ones + done, 2048 - done < MEM_ZEROS_SIZE ? 2048 - done : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    for (uint32_t face = 0; face < 4; face += 2) {
        for (uint32_t row = 0; row < 16; ++row) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ones)[face * 128 + row * 8] = 0x3F80;
        }
    }
    cb_push_back(cb, 1);
}

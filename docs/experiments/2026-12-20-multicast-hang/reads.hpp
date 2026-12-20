#pragma once
#include "api/dataflow/dataflow_api.h"

// Reads 16 rows of 320 bytes from the L1 of other cores, as the programs read routing weights.
FORCE_INLINE void read_rows(uint32_t to) {
    static uint32_t at = 0;
    for (uint32_t t = 0; t < 16; ++t) {
        const uint32_t core = (at + t) % 64;  // of the 8 x 8 grid, which starts at (18, 18)
        noc_async_read(get_noc_addr(18 + core % 8, 18 + core / 8, to), to + t * 320, 320);
    }
    noc_async_read_barrier();
    at += 16;
}

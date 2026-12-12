#pragma once
#include "../../../../common/ops/kernels/rows.hpp"

constexpr uint32_t FULL_BF16_TILE = 2048;

// Offset of element (row, col) in a full 32x32 tile of `size`-byte elements.
constexpr uint32_t full_tile_offset(uint32_t row, uint32_t col, uint32_t size) {
    return (((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15)) * size;
}

#if !defined(UCK_CHLKC_UNPACK) && !defined(UCK_CHLKC_MATH) && !defined(UCK_CHLKC_PACK)
// Zeroes `bytes` of L1 by reads of the core's zero region, which is far faster than stores from a
// RISC (about 6 us per 8 KB). Waits for every outstanding read.
FORCE_INLINE void zero_l1(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t i = 0; i < bytes; i += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, addr + i, bytes - i < MEM_ZEROS_SIZE ? bytes - i : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
}

// Sets entry (row, col) of a full bf16 tile to one.
FORCE_INLINE void set_full_one(uint32_t addr, uint32_t row, uint32_t col) {
    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr)[full_tile_offset(row, col, 2) / 2] = 0x3F80;
}
#endif

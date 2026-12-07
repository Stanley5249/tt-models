// Geometry of "row tiles": tiles of TILE_H rows and 32 columns (two faces side by side below 32 rows).
#pragma once
#include <cstdint>

#ifndef TILE_H
#define TILE_H 32
#endif

constexpr uint32_t BF16_TILE = 64 * TILE_H;
constexpr uint32_t F32_TILE = 128 * TILE_H;
constexpr uint32_t FULL_BF16_TILE = 2048;

// Byte offset of columns 16 * f .. 16 * f + 15 of a row, for elements of `size` bytes.
constexpr uint32_t face_row(uint32_t row, uint32_t f, uint32_t size) {
#if TILE_H == 32
    return (((row >> 4) * 2 + f) * 16 + (row & 15)) * 16 * size;
#else
    return (f * TILE_H + row) * 16 * size;
#endif
}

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

// Geometry of "row tiles": tiles of TILE_H rows and 32 columns (two faces side by side below 32 rows).
#pragma once
#include <cstdint>

#ifndef TILE_H
#define TILE_H 32
#endif

constexpr uint32_t BF16_TILE = 64 * TILE_H;
constexpr uint32_t F32_TILE = 128 * TILE_H;

// Byte offset of columns 16 * f .. 16 * f + 15 of a row, for elements of `size` bytes.
constexpr uint32_t face_row(uint32_t row, uint32_t f, uint32_t size) {
#if TILE_H == 32
    return (((row >> 4) * 2 + f) * 16 + (row & 15)) * 16 * size;
#else
    return (f * TILE_H + row) * 16 * size;
#endif
}

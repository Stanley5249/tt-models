// The keys and values of the sequences lie in blocks that vLLM hands out. A block holds BLOCK tile rows of every head:
// tile (block, head, tile row, d). A page table has one row per lane, entry i for the positions of the i-th block.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t BLOCK = 2;  // tile rows

// Reads the table entries of the tile rows [lo, hi) to `l1`, which needs 64 spare bytes. Returns where entry 0 would lie.
template <typename Accessor>
uint32_t read_table(const Accessor& table, uint32_t page, uint32_t lo, uint32_t hi, uint32_t l1) {
    const uint32_t first = lo / BLOCK * 4 & ~31u, end = ((hi - 1) / BLOCK + 1) * 4;
    noc_async_read(table.get_noc_addr(page, first), l1, (end - first + 31) & ~31u);
    return l1 - first;
}

inline uint32_t cache_page(uint32_t table, uint32_t heads, uint32_t head, uint32_t row, uint32_t dt) {
    const uint32_t block = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table)[row / BLOCK];
    return ((block * heads + head) * BLOCK + row % BLOCK) * dt;
}

// Where the rows of a pass belong. One record per group of rows that lie in one tile row of the
// sequence's cache: a prefill pass has a record per 32 positions, a decode step one per user.
#pragma once
#include <cstdint>

struct Part {
    uint32_t slot;      // sequence
    uint32_t position;  // tile row of the sequence
    uint32_t tile;      // tile row of the pass
    uint32_t from;      // first row in that tile
    uint32_t to;        // first row in the sequence's tile
    uint32_t count;     // rows, 0 for an idle user
    uint32_t spare[2];
};
static_assert(sizeof(Part) == 32);

constexpr uint32_t FACE16 = 512;  // bytes of a bf16 face

// The offset of the left half of a row in a bf16 tile. The right half is one face later.
inline uint32_t row16(uint32_t row) { return (row >> 4) * 2 * FACE16 + (row & 15) * 32; }

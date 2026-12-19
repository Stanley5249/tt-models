// Where the rows of a pass belong. One record per group of rows that the attention handles together: a
// prefill pass has a record per 32 positions, a decode step one per lane.
#pragma once
#include <cstdint>

struct Part {
    uint32_t lane;      // sequence
    uint32_t position;  // tile row of the sequence that holds the first row
    uint32_t tile;      // tile row of the pass
    uint32_t from;      // first row in that tile
    uint32_t to;        // place of the first row in the sequence's tile. Later rows may reach the next tile.
    uint32_t count;     // rows, 0 for an idle lane
    uint32_t start;     // first position of the lane in this pass
    uint32_t end;       // after its last one
    int32_t resume;     // snapshot that holds the convolution inputs before `start`, -1 for the lane itself
    int32_t save;       // snapshot to fill, or -1
    uint32_t save_at;   // position that the snapshot continues from
    uint32_t spare[5];
};
static_assert(sizeof(Part) == 64);

constexpr uint32_t FACE16 = 512;  // bytes of a bf16 face

// The offset of the left half of a row in a bf16 tile. The right half is one face later.
inline uint32_t row16(uint32_t row) { return (row >> 4) * 2 * FACE16 + (row & 15) * 32; }

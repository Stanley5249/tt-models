// Shared by the QSA decode score kernels.
#pragma once
#include <cstdint>

namespace qsa_score {
constexpr uint32_t CB_Q = 0;  // the queries [QT tile rows][KT]
constexpr uint32_t CB_K = 1;  // a block's keys [KT]
constexpr uint32_t CB_H = 2;  // the head sums [QT]
constexpr uint32_t CB_CTL = 3;  // a lane's block count
constexpr uint32_t CB_S = 4;  // a block's scores per query tile row, fp32
constexpr uint32_t CB_OUT = 5;  // a block's summed scores, fp32
constexpr uint32_t CB_SCRATCH = 6;  // the reader's positions, then a table row
constexpr uint32_t CB_WPOS = 7;  // the writer's positions
constexpr uint32_t KT = 4;  // tiles across the 128 key dims
constexpr uint32_t BF16_TILE = 2048;
constexpr uint32_t F32_TILE = 4096;
constexpr uint32_t SLOTS = 16;  // groups per cache block

constexpr uint32_t up32(uint32_t x) { return (x + 31) & ~31u; }

// the cache blocks with visible groups of lane b: up to the group before its rows' largest position
template <uint32_t PER_LANE>
inline uint32_t lane_blocks(volatile int32_t* pos, uint32_t b) {
    int32_t best = -1;
    for (uint32_t r = 0; r < PER_LANE; ++r) {
        best = pos[b * PER_LANE + r] > best ? pos[b * PER_LANE + r] : best;
    }
    if (best < 0) {
        return 0;
    }
    const uint32_t vis = uint32_t(best + 1) / 4;
    return (vis + SLOTS - 1) / SLOTS;
}
}  // namespace qsa_score

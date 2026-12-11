// QSA sparse prefill attention: the buffers that its planner, loader and compute kernels share (see qsa.py `attend`).
#pragma once

#include <cstdint>

namespace qsa_attend {

#ifndef ATTEND_HEADS
#define ATTEND_HEADS 8
#endif
constexpr uint32_t ALL_HEADS = 8;  // query heads per chip: one KV head
constexpr uint32_t HEADS = ATTEND_HEADS;  // the query heads of a core, from a runtime first head
constexpr uint32_t DT = 8;  // head dim tiles
constexpr uint32_t ROW_TILES = ALL_HEADS * DT;  // the tiles of a pass's tile row in the output
constexpr uint32_t Q_TILES = HEADS * DT;  // the tiles of a core's heads in a tile row

constexpr uint32_t CB_Q = 0;  // [HEADS x DT] bf16: tile row of each head
constexpr uint32_t CB_K = 1;  // [DT x SK]: the chunk's key tiles, transposed
constexpr uint32_t CB_V = 2;  // [SK x DT]
constexpr uint32_t CB_MASK = 3;  // [HEADS x SK] bf16: the same SK tiles for every head
constexpr uint32_t CB_IDENTITY = 4;
constexpr uint32_t CB_COL_IDENTITY = 5;
constexpr uint32_t CB_QK = 6;
constexpr uint32_t CB_OUT_A = 7;
constexpr uint32_t CB_OUT_B = 8;
constexpr uint32_t CB_MAX_A = 9;
constexpr uint32_t CB_MAX_B = 10;
constexpr uint32_t CB_SUM_A = 11;
constexpr uint32_t CB_SUM_B = 12;
constexpr uint32_t CB_EXP_DIFF = 13;
constexpr uint32_t CB_OUT = 14;
constexpr uint32_t CB_RANGE = 15;  // planner -> compute: [0, chunks) of each Q chunk, 16 bytes
constexpr uint32_t CB_IDS = 16;  // planner -> loader: a unit's chunk count, then each chunk's key tiles, 32 bytes
constexpr uint32_t CB_PLAN = 17;  // planner scratch
constexpr uint32_t CB_LOAD = 18;  // loader scratch: the page table row
constexpr uint32_t CB_UNUSED = 31;

constexpr uint32_t GROUPS_PER_TILE = 8;  // 4-token groups of a key tile
constexpr uint32_t BLOCK_TILES = 2;  // key tiles of a cache block (64 positions)
constexpr uint32_t BF16_TILE = 2048;

}  // namespace qsa_attend

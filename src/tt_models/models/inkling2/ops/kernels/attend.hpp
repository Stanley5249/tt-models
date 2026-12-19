// Relative attention: layout shared by the kernels.
//
// A unit is one key/value head and the queries of one part (rows.hpp), for the HEADS query heads that share it. Its
// keys are split over SHARDS cores, one job per core. The scores of a job are one matmul, whose inner dimension
// holds three parts:
//
//   queries   [ q (DT tiles) | r on the diagonal (RT tiles) | identity (MT tiles) ]
//   keys      [ k            | distance table               | mask                ]^T
//
// The table has 16 rows for every place i of a query in its tile, so the table can give every query its own
// distances. Places go beyond 31, because the rows of a decode step may reach into the next tile.
//
//   PREFILL   A part is a tile row, and a query stays at its place.
//   step      A part has at most ROWS queries, which move to the first rows. Only the tiles of r and of the table that
//             they use take part, and the SFPU skips the other rows.
//
// With ROW_TILES (a decode step of the target), the tensors have tiles of the step's live rows, and the buffers have
// tiles of TILE_H rows. The result is also multiplied by the sigmoid of a gate.
//
// The score exponents are bounded, because the model clips q, k and r. So exp(score) fits fp32, the softmax needs no
// maximum, and the sums over the keys simply add up: over the chunks of a job, and then over the jobs. Job s of a
// unit receives the sums of job s + 2^round, if s is a multiple of 2^(round + 1). Job 0 ends with all of them.
#pragma once
#include <cstdint>

#ifndef TILE_H
#define TILE_H 32
#endif

constexpr uint32_t CB_Q = 0;      // [HEADS][DT] queries, already scaled
constexpr uint32_t CB_X = 1;      // [HEADS][NEAR_IN] r on the diagonal, and the identity
constexpr uint32_t CB_TABLE = 2;  // [NEAR_IN][WINDOW] distance table and mask, transposed tiles
constexpr uint32_t CB_K = 3;      // [DT][CHUNK] keys of a chunk
constexpr uint32_t CB_V = 4;      // [CHUNK][DT + 1] values, and a tile of ones
constexpr uint32_t CB_SINK = 5;   // [HEADS] the sink of each query in every column
constexpr uint32_t CB_R = 6;      // scratch of the reader
constexpr uint32_t CB_W = 7;      // [CHUNK] exp(scores)
constexpr uint32_t CB_ACC = 8;    // [HEADS][DT + 1] running sums
constexpr uint32_t CB_PARTS = 9;  // the records of rows.hpp
constexpr uint32_t CB_PAGES = 10;    // page table entries of the reader
constexpr uint32_t CB_PAGES_W = 11;  // and of the writer
constexpr uint32_t CB_SUMS = 12;     // [rounds][HEADS][DT + 1] received sums
constexpr uint32_t CB_GATE = 13;     // [HEADS][DT] with ROW_TILES, for job 0
constexpr uint32_t CB_OUT = 16;      // [HEADS][DT] the result

constexpr uint32_t HEADS = get_compile_time_arg_val(0);
constexpr uint32_t DT = get_compile_time_arg_val(1);
constexpr uint32_t RT = get_compile_time_arg_val(2);
constexpr uint32_t MT = get_compile_time_arg_val(3);
constexpr uint32_t WINDOW = get_compile_time_arg_val(4);  // key tiles that the table covers
constexpr uint32_t CHUNK = get_compile_time_arg_val(5);
constexpr uint32_t LOCAL = get_compile_time_arg_val(6);   // only the window is attended
constexpr uint32_t ROWS = get_compile_time_arg_val(7);    // most rows of a part
constexpr uint32_t SHARDS = get_compile_time_arg_val(8);  // a power of two
constexpr uint32_t PARTS = get_compile_time_arg_val(9);
constexpr bool PREFILL = ROWS == 32;
static_assert(ROWS <= TILE_H);
constexpr uint32_t NEAR_IN = RT + MT;
constexpr uint32_t VT = DT + 1;
constexpr uint32_t SUMS = HEADS * VT;

// The key tiles [lo, hi) of a job. The table's column 0 is key tile `column0`, which may be negative, and the table
// starts to matter at `near`.
struct Keys {
    uint32_t lo, near, hi;
    int32_t column0;
    uint32_t jobs;  // jobs of the unit that have keys: the first ones
};

inline Keys keys_of(uint32_t position, uint32_t to, uint32_t count, uint32_t shard) {
    const uint32_t end = position + (to + count - 1) / 32 + 1;
    const int32_t column0 = static_cast<int32_t>(position) - static_cast<int32_t>(WINDOW - 2);
    const uint32_t near = column0 > 0 ? column0 : 0, first = LOCAL ? near : 0;
    const uint32_t total = end - first, each = total / SHARDS, extra = total % SHARDS;
    const uint32_t lo = first + shard * each + (shard < extra ? shard : extra);
    return {lo, near, lo + each + (shard < extra ? 1 : 0), column0, total < SHARDS ? total : SHARDS};
}

// The end of the chunk that starts at key tile `at`. No chunk straddles `near`.
inline uint32_t chunk_end(const Keys& keys, uint32_t at) {
    const uint32_t end = at < keys.near && keys.near < keys.hi ? keys.near : keys.hi;
    return at + CHUNK < end ? at + CHUNK : end;
}

// Whether job `shard` receives sums in a round, and whether it sends its own after `round` rounds.
inline bool receives(uint32_t shard, uint32_t round, uint32_t jobs) {
    return (shard & ((2u << round) - 1)) == 0 && shard + (1u << round) < jobs;
}

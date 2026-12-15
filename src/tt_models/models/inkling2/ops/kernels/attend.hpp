// Relative attention of a prefill pass: layout shared by the kernels.
//
// A unit is one key/value head and the queries of one tile row of a sequence, for the HEADS query heads that share
// it. Its scores are one matmul. The inner dimension holds three parts:
//
//   queries   [ q (DT tiles) | r on the diagonal (RT tiles) | identity ]
//   keys      [ k            | distance table               | mask     ]^T
//
// Row i of the second part holds the query's r in columns 16 i to 16 i + 15 and zeros elsewhere, so
// the table can give every row its own distances. A unit of a decode step has one live row, so it takes only that
// row's tile of r and of the table. The row moves to row 0, so the SFPU can skip the rest. The score exponents are bounded, because the model
// clips q, k and r, so exp(score) fits fp32 and the softmax needs no maximum. Sums over the key
// chunks then simply add up.
#pragma once
#include <cstdint>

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
constexpr uint32_t CB_OUT = 16;   // [DT] one head of the result

constexpr uint32_t HEADS = get_compile_time_arg_val(0);
constexpr uint32_t DT = get_compile_time_arg_val(1);
constexpr uint32_t RT = get_compile_time_arg_val(2);
constexpr uint32_t WINDOW = get_compile_time_arg_val(3);  // key tiles that the table covers
constexpr uint32_t CHUNK = get_compile_time_arg_val(4);
constexpr uint32_t LOCAL = get_compile_time_arg_val(5);  // only the window is attended
constexpr uint32_t SINGLE = get_compile_time_arg_val(6);  // decode: one row per unit, with RT = 1
constexpr uint32_t NEAR_IN = RT + 1;
constexpr uint32_t VT = DT + 1;

// The key tiles [lo, hi) of query tile row `row`, split at `near`, where the table starts.
struct Keys {
    uint32_t lo, near, hi;
};

inline Keys keys_of(uint32_t row) {
    const uint32_t hi = row + 1;
    const uint32_t near = hi > WINDOW ? hi - WINDOW : 0;
    return {LOCAL ? near : 0, near, hi};
}

// The end of the chunk that starts at key tile `at`. No chunk straddles `near`.
inline uint32_t chunk_end(const Keys& keys, uint32_t at) {
    const uint32_t end = at < keys.near ? keys.near : keys.hi;
    return at + CHUNK < end ? at + CHUNK : end;
}

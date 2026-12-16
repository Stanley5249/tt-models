// What a decode step does with the projections of each head: layout shared by the kernels.
//
// A core handles one head of one stream, DT tiles of the ROWS live rows.
//
//   keys_*      keys or values: convolve (window.hpp), limit or normalize the rows, and store them in the cache
//   queries_*   queries and their r: limit the rows, and multiply them by the score scale of their position
#pragma once
#include "convolve.hpp"

// Keys use the buffers of convolve.hpp. CB_X of a query holds [DT] queries, and then r.
constexpr uint32_t CB_ONES = 6;      // ones in column 0: a matmul with it sums up rows
constexpr uint32_t CB_TAU = 7;       // the score scale in column 0
constexpr uint32_t CB_Y = 8;         // [DT] the result of the convolution
constexpr uint32_t CB_SQUARE = 9;    // [1]
constexpr uint32_t CB_SCALE = 10;    // factors of the rows in column 0
constexpr uint32_t CB_PARTS_W = 11;  // the records for the writer
constexpr uint32_t CB_PAGES = 12;    // entries of a page table
constexpr uint32_t CB_OLD = 13;      // [DT] tiles of the cache

constexpr uint32_t DT = get_compile_time_arg_val(0);
constexpr uint32_t ROWS = get_compile_time_arg_val(1);
constexpr uint32_t FLAG = get_compile_time_arg_val(2);  // keys: with CB_CHANGE, queries: with CB_TAU
constexpr uint32_t SHORT = ROWS * 64;                   // bytes of a bf16 tile

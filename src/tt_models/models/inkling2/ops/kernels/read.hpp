// The input of a sublayer: layout shared by the kernels.
//
// In a decode step, tiles of the tokens have only the ROWS live rows, so everything that moves or computes them takes
// less time. A prefill pass has several rows of whole tiles.
//
// A stream turns the residual stream into one normalized input. A job is one tile row of a stream. CORES cores share
// it, and each holds W of the width tiles. They do several jobs after each other, those of a stream in a row.
//
//   round 1   weights of the sources: softmax of their products with a query. The last source is not normalized yet,
//             so its norm comes along. dest = the weighted sum.
//   round 2   only with BANK sources, the loop messages: message = their weighted sum, with a query of its own.
//             A gate of inner size 64 blends it: change = tanh([rms(dest) | rms(message)] @ down @ up),
//             dest = dest + change_0 dest + change_1 message.
//   round 3   out = rms(dest) weight
//
// Everything that crosses the width is a sum over the cores, and happens once per round: every core sends its part
// to all cores, and each adds them. A part holds SCALARS numbers per row, and in round 2 also the gate's inner tiles.
#pragma once
#include <cstdint>

constexpr uint32_t CB_X = 0;        // [SOURCES + BANK][W]
constexpr uint32_t CB_Q = 1;        // [1 or 2][W] queries, in column 0
constexpr uint32_t CB_WEIGHT = 2;   // [W] the weight of the norm
constexpr uint32_t CB_DOWN = 3;     // [2][W][INNER] for dest and for message
constexpr uint32_t CB_UP = 4;       // [INNER][2][W]
constexpr uint32_t CB_ONES = 5;     // ones in column 0: a matmul with it sums up rows
constexpr uint32_t CB_SQUARE = 6;   // [1] sum of squared tiles
// Every round takes all SCALARS tiles of the next two, so the tiles of a round are never split.
constexpr uint32_t CB_PART = 7;     // this core's numbers of a round, one tile each, in column 0
constexpr uint32_t CB_ALL = 8;      // those of all cores, core i in column i
constexpr uint32_t CB_MIX = 9;      // [SOURCES + BANK] weights of the sources
constexpr uint32_t CB_DEST = 10;    // [W]
constexpr uint32_t CB_MESSAGE = 11; // [W]
constexpr uint32_t CB_INNER = 12;   // [2][INNER] this core's part
constexpr uint32_t CB_INNERS = 13;  // [CORES][2][INNER]
constexpr uint32_t CB_SCALE = 14;   // inverse norms
constexpr uint32_t CB_SUM = 15;     // [2][INNER]
constexpr uint32_t CB_OUT = 16;     // [W]
constexpr uint32_t CB_SMALL = 17;   // [INNER]
constexpr uint32_t CB_CHANGE = 18;  // [2][W]
constexpr uint32_t CB_BLEND = 19;   // [W]
constexpr uint32_t CB_STAGE = 20;   // [ROUNDS][CORES] received numbers
constexpr uint32_t CB_SEND = 21;

constexpr uint32_t W = get_compile_time_arg_val(0);
constexpr uint32_t CORES = get_compile_time_arg_val(1);
constexpr uint32_t SOURCES = get_compile_time_arg_val(2);
constexpr uint32_t BANK = get_compile_time_arg_val(3);
constexpr uint32_t ROWS = get_compile_time_arg_val(4);  // height of the tiles: the live rows, at most 16, or 32

constexpr uint32_t INNER = 2;
constexpr uint32_t WIDTH = W * CORES;
constexpr uint32_t ROUNDS = 3;
constexpr uint32_t SCALARS = 1 + SOURCES + BANK;  // the most in a round

constexpr uint32_t scalars_of(uint32_t round) { return round == 0 ? SCALARS : round == 1 ? 2 : 1; }
constexpr bool has(uint32_t round) { return round != 1 || BANK != 0; }

constexpr uint32_t BF16 = 2048;                          // a whole tile
constexpr uint32_t SHORT = ROWS * 64, F32 = ROWS * 128;  // tiles of the live rows
constexpr uint32_t BLOCK = SCALARS * ROWS * 4;  // bytes of a core's numbers

// The first word of a row of an fp32 tile. Rows 16 to 31 are in the third face.
inline uint32_t word_of(uint32_t row) { return row < 16 ? row * 16 : row * 16 + 256; }

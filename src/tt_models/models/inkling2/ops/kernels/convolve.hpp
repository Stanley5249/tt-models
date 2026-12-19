// A causal convolution over TAPS tokens: layout shared by the kernels.
//
// The state holds the latest inputs of every sequence. Row p % 32 of tile row `lane` has the input of position p,
// so a step that wrote too many positions needs no repair: the next one reads by position, and overwrites them.
// Snapshots follow the lanes, eight in a tile row: row p % 4 of a snapshot's four rows.
//
// A unit is one width tile. The taps of a unit hold one factor per channel and lag. With CHANGE, every row adds a
// number of its own to the taps of a lag, one for the four width tiles of a head.
#pragma once
#include <cstdint>

constexpr uint32_t CB_X = 0;       // [T][TAPS] the inputs by lag
constexpr uint32_t CB_TAPS = 1;    // [TAPS]
constexpr uint32_t CB_PARTS = 2;   // the records of rows.hpp
constexpr uint32_t CB_CHANGE = 3;  // [T][TAPS] the change of the taps in the first column
constexpr uint32_t CB_RAW = 4;     // scratch: the column [T] of x, the change [T], and the rows of the state
constexpr uint32_t CB_RESIDUAL = 5;  // a decode step: what the result adds to
constexpr uint32_t CB_OUT = 16;    // [T]
constexpr uint32_t TAPS = 4, LAGS = TAPS - 1;

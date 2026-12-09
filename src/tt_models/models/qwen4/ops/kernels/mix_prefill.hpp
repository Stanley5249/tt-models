// Prefill programs of the hyper-connection mix (see ops/mix_prefill.py). Every core takes a run of
// work units; a tile is bf16 [32, 32].
#pragma once
#include <cstdint>

// mix_norm: a unit is (stream s, tile row r) of x [1, S, T, H].
constexpr uint32_t CB_X = 0;      // x tiles, CH at a time (with INJECT)
constexpr uint32_t CB_Y = 1;      // y tiles, CH at a time (with INJECT)
constexpr uint32_t CB_W = 2;      // w_s,r: the injection weight of every row in column 0
constexpr uint32_t CB_G = 3;      // gamma_s / S in row 0 of its tiles, CH at a time
constexpr uint32_t CB_SEL = 4;    // ones in column 0: a matmul with it sums the rows
constexpr uint32_t CB_X2 = 5;     // the unit's H_T residual tiles, kept for both passes
constexpr uint32_t CB_SQ = 6;     // fp32: the squares of a row tile summed over its tiles
constexpr uint32_t CB_INV = 7;    // fp32: rsqrt(mean square + eps) in column 0
constexpr uint32_t CB_T = 8;      // fp32: x2 * gamma / S, CH at a time
constexpr uint32_t CB_X2OUT = 16; // the residual on its way out (with INJECT)
constexpr uint32_t CB_XN = 17;    // x2 * inv * gamma / S on its way out

// mix_gate: a unit is (tile row r, CJ column tiles); CB_U and CB_N hold the S streams of them.
constexpr uint32_t CB_U = 0;
constexpr uint32_t CB_N = 1;
constexpr uint32_t CB_MIX = 16;

constexpr uint32_t TB = 2048;  // bytes of a bf16 tile

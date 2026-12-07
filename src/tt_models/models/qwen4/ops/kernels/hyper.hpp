// Gated Residual ("hyper-connection") mix of Qwen4 as one program per chip.
//
// The residual holds S streams of H columns. Worker q owns columns q * NCOL .. q * NCOL + NCOL - 1 of
// every stream, K_T = S * NCOL tiles in the order (stream, column). Per call:
//
//   0. INJECT: x += y (bcast over streams) * w_s, with w the injection weights of an earlier mix
//   1. per stream, the elementwise sum of squares of its tiles            -> every reducer
//   2. u[c, s] = x_s @ Wd[s rows, c] for the WD_COLS column tiles of Wd    -> reducer c
//   3. reducer c: inv_s = rsqrt(sum_s / H + eps), r = sum_s inv_s * u[c, s]
//        c < LOW_T: low_c = silu(r), multicast to the workers; reducer 0 also multicasts inv
//        c = LOW_T: w = 2 sigmoid(r), written as S tiles with w_s in column 0
//   4. worker: mixed_j = sum_s sigmoid(low @ Wu[:, (s, j)]) * x_s,j * inv_s * gamma_s,j / S
//
// Wd carries 1 / S and the norm weight gamma; the gamma tiles of step 4 carry gamma / S.
#pragma once
#include <cstdint>
#include "rows.hpp"

constexpr uint32_t W = get_compile_time_arg_val(0);        // workers
constexpr uint32_t NCOL = get_compile_time_arg_val(1);     // column tiles per stream per worker
constexpr uint32_t S = get_compile_time_arg_val(2);        // streams
constexpr uint32_t LOW_T = get_compile_time_arg_val(3);    // tiles of the low-rank projection
constexpr bool INJECT = get_compile_time_arg_val(4) == 1;  // add an earlier block output first
constexpr bool COMBINE = get_compile_time_arg_val(5) == 1;  // also compute injection weights
constexpr uint32_t W_TILE = get_compile_time_arg_val(6);   // bytes of a weight tile
constexpr uint32_t NEXT_CT = 7;

constexpr uint32_t K_T = S * NCOL;                 // x tiles per worker
constexpr uint32_t WD_COLS = LOW_T + (COMBINE ? 1 : 0);
constexpr uint32_t WD_T = K_T * WD_COLS;           // Wd tiles per worker
constexpr uint32_t WU_T = LOW_T * K_T;             // Wu tiles per worker
constexpr uint32_t REDUCERS = WD_COLS;
constexpr uint32_t RIN_T = 2 * S;                  // tiles a worker sends to a reducer: sums, then u

constexpr uint32_t CB_X = 0;     // worker: x tiles, bf16
constexpr uint32_t CB_Y = 1;     // worker: block output tiles of its columns, bf16
constexpr uint32_t CB_WI = 2;    // worker: injection weights, S tiles with w_s in column 0
constexpr uint32_t CB_W = 3;     // worker: Wd then Wu block
constexpr uint32_t CB_G = 4;     // worker: gamma / S tiles
constexpr uint32_t CB_XN = 5;    // worker: x after injection
constexpr uint32_t CB_SQ = 6;    // worker: S fp32 sum-of-squares tiles
constexpr uint32_t CB_U = 7;     // worker: WD_COLS * S fp32 tiles, index c * S + s
constexpr uint32_t CB_INV = 8;   // worker: S fp32 tiles, inv_s in column 0
constexpr uint32_t CB_LOW = 9;   // worker: LOW_T bf16 tiles
constexpr uint32_t CB_XS = 10;   // worker: x * inv * gamma / S, fp32
constexpr uint32_t CB_MIX = 11;  // worker: NCOL bf16 output tiles
constexpr uint32_t CB_RIN = 12;  // reducer: RIN_T fp32 tiles from every worker
constexpr uint32_t CB_CONST = 13;  // reducer: ones in column 0, then S one-hot selectors (bf16, full)
constexpr uint32_t CB_RSUM = 14;   // reducer: S fp32 tiles
constexpr uint32_t CB_RU = 15;     // reducer: S fp32 tiles
constexpr uint32_t CB_RINV = 16;   // reducer: S fp32 tiles
constexpr uint32_t CB_RTMP = 17;   // reducer: one bf16 tile
constexpr uint32_t CB_ROUT = 18;   // reducer: its output tiles, bf16

constexpr uint32_t SEM_RIN = 0;  // reducer: workers whose tiles arrived
constexpr uint32_t SEM_INV = 1;  // worker: inv arrived
constexpr uint32_t SEM_LOW = 2;  // worker: low tiles that arrived

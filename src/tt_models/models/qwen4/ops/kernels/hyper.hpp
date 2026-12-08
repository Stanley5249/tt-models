// Gated Residual ("hyper-connection") mix of Qwen4 as one program per chip.
//
// The residual holds S streams of H columns. Worker q owns columns q * NCOL .. q * NCOL + NCOL - 1 of
// every stream, K_T = S * NCOL tiles in the order (stream, column). Per call:
//
//   0. INJECT: x += y (bcast over streams) * w_s, with w the injection weights of an earlier mix
//   1. per stream, the sum of squares of the worker's tiles                -> the reducer
//      reducer: inv_s = rsqrt(sum_s / H + eps)                         -> every worker
//   2. xs = x * inv_s * gamma / S, then u[c] = xs @ Wd[:, c] for the WD_COLS column tiles of Wd
//                                                                          -> the reducer
//      reducer: low = silu(u[:LOW_T]), multicast to the workers; with COMBINE, w = 2 sigmoid(u[LOW_T]),
//      written as S tiles with w_s in column 0
//   3. worker: mixed_j = sum_s sigmoid(low @ Wu[:, (s, j)]) * xs_s,j
//
// One reducer core sums the workers' partial tiles by matmuls: worker q writes its rows to rows
// q * T .. q * T + T - 1 of full tiles, and selector tiles add up the rows of each token.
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
constexpr uint32_t STACK_T = TILE_H;               // full tiles of stacked rows: W * T / 32
static_assert(W == 32, "the stacked rows of 32 workers fill whole tiles");
static_assert(LOW_T <= 8 && K_T <= 8, "a dest pass holds at most 8 tiles");

// A worker's weight block lies in slots of SLOT tiles, the slots of the prefetcher's ring, which
// compute takes one at a time. Slots of Wd: row k (LOW_T tiles) at slot k / ROWS, tile k % ROWS * LOW_T;
// with COMBINE the injection column (K_T tiles, k order) at tile INJECT_AT of the last of them. Then
// the slots of Wu: row l of the low tiles (K_T tiles) at slot WD_SLOTS + l / ROWS, tile l % ROWS * K_T.
constexpr uint32_t SLOT = 24;
constexpr uint32_t ROWS = SLOT / 8;  // weight rows per slot
static_assert(LOW_T == 8 && K_T == 8, "rows of 8 tiles fill the slots");
constexpr uint32_t WD_SLOTS = (K_T + ROWS - 1) / ROWS;
constexpr uint32_t WU_SLOTS = (LOW_T + ROWS - 1) / ROWS;
constexpr uint32_t W_SLOTS = WD_SLOTS + WU_SLOTS;
constexpr uint32_t INJECT_AT = (K_T - (WD_SLOTS - 1) * ROWS) * LOW_T;
static_assert(!COMBINE || INJECT_AT + K_T <= SLOT, "the injection column fits the last Wd slot");
#ifndef W_CB
#define W_CB CB_W
#endif

constexpr uint32_t CB_X = 0;     // worker: x tiles, bf16
constexpr uint32_t CB_Y = 1;     // worker: block output tiles of its columns, bf16
constexpr uint32_t CB_WI = 2;    // worker: injection weights, S tiles with w_s in column 0
constexpr uint32_t CB_W = 3;     // worker: Wd then Wu block, from the DRAM
constexpr uint32_t CB_RING = 24;  // worker: the same from the prefetcher's ring
constexpr uint32_t CB_G = 4;     // worker: gamma / S tiles
constexpr uint32_t CB_XN = 5;    // worker: x after injection
constexpr uint32_t CB_SQ = 6;    // worker: S fp32 elementwise sum-of-squares tiles
constexpr uint32_t CB_SEL = 7;   // worker: S full bf16, ones in column s
constexpr uint32_t CB_SUM = 8;   // worker: 1 fp32 tile, row sums of stream s in column s
constexpr uint32_t CB_INV = 9;   // worker: S fp32 tiles, inv_s in column 0 (multicast)
constexpr uint32_t CB_XS = 10;   // worker: x * inv * gamma / S, bf16
constexpr uint32_t CB_U = 11;    // worker: WD_COLS fp32 tiles
constexpr uint32_t CB_LOW = 12;  // worker: LOW_T bf16 tiles (multicast)
constexpr uint32_t CB_MIX = 13;  // worker: NCOL bf16 output tiles
constexpr uint32_t CB_RIN = 14;   // reducer: STACK_T full fp32 tiles of stacked sums
constexpr uint32_t CB_RSEL = 15;  // reducer: STACK_T bf16 selectors
constexpr uint32_t CB_CONST = 16;  // reducer: S full bf16 tiles that move column s to column 0
constexpr uint32_t CB_RTOT = 17;   // reducer: a total, fp32
constexpr uint32_t CB_RINV = 18;   // reducer: S fp32 tiles
constexpr uint32_t CB_RLOW = 19;   // reducer: LOW_T bf16 tiles
constexpr uint32_t CB_RW = 20;     // reducer: S bf16 tiles
constexpr uint32_t CB_RU = 21;     // reducer: WD_COLS * STACK_T full fp32 tiles of stacked u

constexpr uint32_t SEM_RIN = 0;  // reducer: worker messages (sums, then u) that arrived
constexpr uint32_t SEM_INV = 1;  // worker: inv arrived
constexpr uint32_t SEM_LOW = 2;  // worker: low arrived

#if !defined(UCK_CHLKC_UNPACK) && !defined(UCK_CHLKC_MATH) && !defined(UCK_CHLKC_PACK)
// Writes the TILE_H rows of a short fp32 tile at `src` to rows q * TILE_H .. of the stacked full
// tiles at `dst` on core (x, y).
FORCE_INLINE void write_stacked(uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t q) {
    for (uint32_t t = 0; t < TILE_H;) {
        const uint32_t row = q * TILE_H + t;
        const uint32_t r = row & 31;
        uint32_t n = 16 - (r & 15);  // rows left in this face row
        if (n > TILE_H - t) {
            n = TILE_H - t;
        }
        const uint32_t tile = dst + (row >> 5) * 4096 + (r >> 4) * 2048 + (r & 15) * 64;
        for (uint32_t f = 0; f < 2; ++f) {
            noc_async_write(src + f * TILE_H * 64 + t * 64, get_noc_addr(x, y, tile + f * 1024), n * 64);
        }
        t += n;
    }
}
#endif

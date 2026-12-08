// Gated DeltaNet decode step of one value head per core, in chunked form (see ops/gdn.py).
//
// A step takes T <= 8 tokens of each of LANES sequences, whose states are separate tensors. A core
// runs one head of every lane of its group, one lane after the other. Per head h (key head h / GROUP):
//
//   conv:   x_t = silu(sum_tau w_tau * xext[t + tau]) over the 12 q, k, v channel tiles, where xext
//           holds 3 history rows, then the T new rows; the reader cuts the shifted windows
//   norm:   q = l2norm(q) / sqrt(128), k = l2norm(k)
//   gates:  g = max(-exp(A_log) * softplus(a + dt_bias), -10), beta = sigmoid(b)
//
// With c the cumulative sum of g over the step's tokens and G_t = exp(c_t), the state after token t
// of the step is S_t = G_t (S + sum_{u <= t} k_u D_u), where D_u = d_u / G_u and d is the delta of
// the rule. D solves (I + B) D = beta v / G - beta k S with B_tu = beta_t k_t . k_u for u < t, and
// the output is o_t = G_t (q_t S + sum_{u <= t} q_t . k_u D_u).
//
// The state in DRAM is the state S before the previous step. A step first folds the accepted
// prefix of a tokens of the previous step into it, S <- G'_{a-1} (S + K'^T D') (primes: stored by
// the previous step), then runs its own tokens.
//
// Token tiles are full tiles with the tokens in rows: [q; k] holds q in rows 0..T-1 and k in rows
// T..2T-1, so one matmul with S serves both. With X = [[0, -A], [0, B]] on those row blocks
// (A_tu = q_t . k_u for u <= t), one triangular inverse gives both results:
//
//   [o / G; D] = (I + X)^-1 diag(1, -1) [q S; beta k S - beta v / G]
//
// X is nilpotent, so (I + X)^-1 = (I - X)(I + X^2)(I + X^4)(I + X^8) up to X^T. The clamp keeps
// 1 / G finite: G >= exp(-10 T).
#pragma once
#include <cstdint>
#include "rows.hpp"

constexpr uint32_t T = get_compile_time_arg_val(0);      // tokens of this step
constexpr uint32_t Q0 = get_compile_time_arg_val(1);     // first q tile of the projection
constexpr uint32_t K0 = get_compile_time_arg_val(2);
constexpr uint32_t V0 = get_compile_time_arg_val(3);
constexpr uint32_t Z0 = get_compile_time_arg_val(4);
constexpr uint32_t AB = get_compile_time_arg_val(5);     // a in columns 0..HV-1, b in HV..2HV-1
constexpr uint32_t GROUP = get_compile_time_arg_val(6);  // value heads per key head
constexpr uint32_t HV = get_compile_time_arg_val(7);     // value heads on this chip
constexpr uint32_t LANES = get_compile_time_arg_val(8);  // sequences of the step, T rows each
constexpr uint32_t NEXT_CT = 9;
static_assert(T >= 1 && T <= 8, "two stacked token blocks must fit in the top faces");
constexpr uint32_t ROWS = LANES * T;  // rows of the step's row tiles: lane b has rows bT .. bT + T - 1
static_assert(ROWS <= 32 && (ROWS & (ROWS - 1)) == 0, "a tile height");
constexpr uint32_t STEP_TILE = 64 * ROWS;  // bytes of a bf16 row tile of the step

constexpr uint32_t D_T = 4;          // tiles of a head dimension
constexpr uint32_t CH = 3 * D_T;     // channel tiles: q, k, v
constexpr uint32_t TAPS = 4;
constexpr uint32_t S_T = D_T * D_T;  // state tiles
constexpr uint32_t F32_FULL = 4096;
constexpr uint32_t STACK = 2 * T;    // rows of stacked token tiles
// factors of the inverse: powers of X up to X^T
constexpr uint32_t FACTORS = T < 2 ? 1 : T < 4 ? 2 : T < 8 ? 3 : 4;

constexpr uint32_t CB_XEXT = 0;   // reader scratch, CH full bf16: 3 history rows, then the new rows
constexpr uint32_t CB_XS = 1;     // CH * TAPS short bf16: rows tau .. tau + T - 1 of xext
constexpr uint32_t CB_CW = 2;     // CH * TAPS short bf16: conv weights on every row
constexpr uint32_t CB_QKV = 3;    // CH short bf16
constexpr uint32_t CB_Z = 4;      // D_T short bf16
constexpr uint32_t CB_AB = 5;     // 1 short bf16
constexpr uint32_t CB_C = 6;      // 2 + D_T short fp32: dt_bias, -exp(A_log), norm weight
constexpr uint32_t CB_ONES = 7;   // 1 full bf16, ones in column 0
constexpr uint32_t CB_SQ = 8;     // 3 short fp32: what one lane pushes, see LA_TILES
constexpr uint32_t CB_INV = 9;    // 3 short fp32
constexpr uint32_t CB_QKVN = 10;  // CH short bf16, to the reader
constexpr uint32_t CB_EGB = 11;   // 2 short fp32: g, beta of every head; to the reader
constexpr uint32_t CB_META = 12;  // a page: accepted tokens a, tokens of the previous step, active
constexpr uint32_t CB_SX = 13;    // S_T full fp32: the stored state, unpacked to dest exactly
constexpr uint32_t CB_S = 14;     // S_T full fp32: the folded state, also to the writer
constexpr uint32_t CB_PREV = 15;  // full fp32: D' (D_T, rows of the accepted tokens), G' (1)
constexpr uint32_t CB_KTP = 16;   // D_T full bf16: K'^T
constexpr uint32_t CB_SIG = 17;   // compute to writer: CB_S holds the folded state
constexpr uint32_t CB_GB = 18;    // 2 full fp32 columns: g, [1; beta]
constexpr uint32_t CB_GW = 19;    // full fp32 column: G, to the writer
constexpr uint32_t CB_K = 20;     // full bf16 constants, see K_*
constexpr uint32_t CB_TOKF = 21;  // full bf16: [q; k] (D_T), [0; -v] (D_T)
constexpr uint32_t CB_GAMS = 22;  // full fp32 columns: W = [G; beta / G], E = [G; 1]
constexpr uint32_t CB_QKB = 23;   // D_T full fp32: [q; beta k]
constexpr uint32_t CB_R = 24;     // D_T full fp32: [q S; beta k S - beta v / G]
constexpr uint32_t CB_LA = 25;    // full fp32 scratch of the 32 x 32 algebra, appended in order
constexpr uint32_t CB_KTC = 26;   // D_T full bf16: [q; k]^T for this kernel
constexpr uint32_t CB_D = 27;     // D_T full fp32: [o; D], to the writer
constexpr uint32_t CB_O = 28;     // D_T short fp32, from the writer
constexpr uint32_t CB_OUT = 29;   // D_T short bf16, to the writer
constexpr uint32_t CB_KT = 30;    // D_T full bf16: [q; k]^T, to the writer (k in columns T..2T-1)
constexpr uint32_t CB_WMETA = 31; // writer scratch: the lane's meta page

// constants in CB_K
constexpr uint32_t K_L2S = 0;  // [t, u] = 1 and [T + t, u] = -1 for u <= t: c over -c
constexpr uint32_t K_L2T = 1;  // [t, u] = 1 for u <= t
constexpr uint32_t K_MS = 2;   // -X mask: [t, T + u] = 1 for u <= t, [T + t, T + u] = -1 for u < t
constexpr uint32_t K_SG = 3;   // diag(1, -1) over the two blocks
constexpr uint32_t K_TILES = 4;

// CB_LA: the tiles one lane appends, so that every lane starts at the base of the ring
constexpr uint32_t LA_TILES = 2 * FACTORS + 2;

// Page of tile k of head h in a per-head DRAM tensor of n tiles per head (see ops/gdn.py).
constexpr uint32_t head_page(uint32_t h, uint32_t k, uint32_t n) { return h * n + k; }

// Byte offset of row r, columns 16 f .. 16 f + 15, in a bf16 row tile of the step. The T rows of a
// lane are consecutive within a face.
constexpr uint32_t step_row(uint32_t r, uint32_t f) {
    return ROWS == 32 ? (((r >> 4) * 2 + f) * 16 + (r & 15)) * 32 : (f * ROWS + r) * 32;
}

// Runtime arguments per lane after the common ones: hist, state, kt, d, g addresses.
constexpr uint32_t LANE_ARGS = 5;

// Word offset of element (row, col) in a short fp32 tile, and in a full fp32 tile.
constexpr uint32_t short_f32_word(uint32_t row, uint32_t col) { return face_row(row, col >> 4, 4) / 4 + (col & 15); }
constexpr uint32_t full_f32_word(uint32_t row, uint32_t col) { return full_tile_offset(row, col, 4) / 4; }

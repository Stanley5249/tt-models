// SFPU functions for the ROWS live rows of a tile: up to 16 in a decode step, or all 32.
//
// The tile functions of tt-metal compute all 32 rows and 32 columns, and take one pass per step. An SFPU iteration
// handles 4 rows and half of a face's 16 columns, so 8 rows of one column take 2 iterations and not 32.
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "../../../../common/ops/kernels/tanh.hpp"
#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_rsqrt.h"

namespace ckernel::sfpu {

constexpr uint32_t SFPU_TILE = 32;  // SFPU rows of a tile

// From four rows of column 0 to the next four. Rows 16 to 31 lie behind the right upper face.
inline void next_fours(int i) {
    // An increment holds at most 3.
    for (int k = 0; k < (i == 3 ? 5 : 1); ++k) {
        sfpi::dst_reg += 2;
    }
}

// Column 0: x -> 1 / sqrt(x scale + epsilon).
template <int FOURS>
inline void inverse_norm_column(uint32_t scale, uint32_t epsilon) {
    for (int i = 0; i < FOURS; ++i) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        x = x * Converter::as_float(scale) + Converter::as_float(epsilon);
        sfpi::dst_reg[0] = _calculate_sqrt_body_<false, true, true>(x);
        next_fours(i);
    }
}

// Column 0: x -> min(factor / sqrt(x scale + epsilon), most).
template <int FOURS>
inline void clip_column(uint32_t scale, uint32_t epsilon, uint32_t factor, uint32_t most) {
    for (int i = 0; i < FOURS; ++i) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        x = x * Converter::as_float(scale) + Converter::as_float(epsilon);
        x = _calculate_sqrt_body_<false, true, true>(x);
        sfpi::dst_reg[0] = sfpi::min(sfpi::vFloat(x * Converter::as_float(factor)), Converter::as_float(most));
        next_fours(i);
    }
}

// Column 0 times that of the tile `BY` tiles ahead.
template <int FOURS, int BY>
inline void multiply_column() {
    for (int i = 0; i < FOURS; ++i) {
        sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[0]) * sfpi::vFloat(sfpi::dst_reg[BY * static_cast<int>(SFPU_TILE)]);
        next_fours(i);
    }
}

// Column 0 of COUNT tiles: softmax over the tiles.
template <int FOURS, uint32_t COUNT>
inline void softmax_column() {
    for (int i = 0; i < FOURS; ++i) {
        for (uint32_t t = 0; t < COUNT; ++t) {
            sfpi::dst_reg[t * SFPU_TILE] = _sfpu_exp_21f_bf16_<true>(sfpi::vFloat(sfpi::dst_reg[t * SFPU_TILE]));
        }
        sfpi::vFloat sum = sfpi::dst_reg[0];
        for (uint32_t t = 1; t < COUNT; ++t) {
            sum = sum + sfpi::vFloat(sfpi::dst_reg[t * SFPU_TILE]);
        }
        const sfpi::vFloat inverse = sfpu_reciprocal_iter<2>(sum);
        for (uint32_t t = 0; t < COUNT; ++t) {
            sfpi::dst_reg[t * SFPU_TILE] = sfpi::vFloat(sfpi::dst_reg[t * SFPU_TILE]) * inverse;
        }
        next_fours(i);
    }
}

template <int ITERATIONS>
inline void exp_face() {
    for (int i = 0; i < ITERATIONS; ++i) {
        sfpi::dst_reg[0] = _sfpu_exp_21f_bf16_<true>(sfpi::vFloat(sfpi::dst_reg[0]));
        sfpi::dst_reg++;
    }
}

// Tiles 0 to COUNT - 1 over the sum of tile COUNT and the exponential of tile COUNT + 1.
template <int ITERATIONS, uint32_t COUNT>
inline void weigh_face() {
    for (int i = 0; i < ITERATIONS; ++i) {
        const sfpi::vFloat sink = _sfpu_exp_21f_bf16_<true>(sfpi::vFloat(sfpi::dst_reg[(COUNT + 1) * SFPU_TILE]));
        const sfpi::vFloat sum = sink + sfpi::vFloat(sfpi::dst_reg[COUNT * SFPU_TILE]);
        const sfpi::vFloat inverse = sfpu_reciprocal_iter<2>(sum);
        for (uint32_t t = 0; t < COUNT; ++t) {
            sfpi::dst_reg[t * SFPU_TILE] = sfpi::vFloat(sfpi::dst_reg[t * SFPU_TILE]) * inverse;
        }
        sfpi::dst_reg++;
    }
}

// Tile t times the sigmoid of tile COUNT + t.
template <int ITERATIONS, uint32_t COUNT>
inline void gate_face() {
    for (int i = 0; i < ITERATIONS; ++i) {
        for (uint32_t t = 0; t < COUNT; ++t) {
            const sfpi::vFloat g = sfpi::dst_reg[(COUNT + t) * SFPU_TILE];
            const sfpi::vFloat bottom = _sfpu_exp_21f_bf16_<true>(-g) + 1.0f;
            sfpi::dst_reg[t * SFPU_TILE] = sfpi::vFloat(sfpi::dst_reg[t * SFPU_TILE]) * sfpu_reciprocal_iter<1>(bottom);
        }
        sfpi::dst_reg++;
    }
}

inline void tanh_constants() {
    sfpi::vConstFloatPrgm0 = TANH_C[5];
    sfpi::vConstFloatPrgm1 = TANH_C[4];
    sfpi::vConstFloatPrgm2 = TANH_C[3];
}

// `tanh_of_absolute` for this tile and the next. Two values at a time share the constants, and each uses the cycle
// that the other one's product needs to settle.
template <int ITERATIONS>
inline void tanh_pair_face() {
    for (int i = 0; i < ITERATIONS; ++i) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[SFPU_TILE];
        a = sfpi::abs(a);
        b = sfpi::abs(b);
        sfpi::vFloat p = a * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat q = b * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        p = p * a + sfpi::vConstFloatPrgm2;
        q = q * b + sfpi::vConstFloatPrgm2;
        sfpi::vFloat c = TANH_C[2];
        p = p * a + c;
        q = q * b + c;
        c = TANH_C[1];
        p = p * a + c;
        q = q * b + c;
        c = TANH_C[0];
        p = p * a + c;
        q = q * b + c;
        p = p * a;
        q = q * b;
        p = sfpi::min(p, 1.0f);
        q = sfpi::min(q, 1.0f);
        sfpi::dst_reg[0] = sfpi::copysgn(p, sfpi::vFloat(sfpi::dst_reg[0]));
        sfpi::dst_reg[SFPU_TILE] = sfpi::copysgn(q, sfpi::vFloat(sfpi::dst_reg[SFPU_TILE]));
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

constexpr int FOURS = (ROWS + 3) / 4;
static_assert(ROWS <= 16 || ROWS == 32, "live rows in the upper faces, or all");
// of the functions for whole faces
#define LIVE_FACES (ROWS > 16 ? VectorMode::RC : VectorMode::R)
constexpr int FACE_STEPS = ROWS > 16 ? 8 : 2 * FOURS;

ALWI void inverse_norm_init() { MATH(SFPU_UNARY_INIT_FN(rsqrt, sfpu::rsqrt_init, (false))); }
ALWI void inverse_norm_live(uint32_t tile, uint32_t scale, uint32_t epsilon) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, inverse_norm_column, (FOURS), tile, VectorMode::None, scale, epsilon));
}

// After inverse_norm_init().
ALWI void clip_live(uint32_t tile, uint32_t scale, uint32_t epsilon, uint32_t factor, uint32_t most) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, clip_column, (FOURS), tile, VectorMode::None, scale, epsilon, factor, most));
}

// Needs no init. `BY`: the distance to the factor's tile.
template <int BY>
ALWI void multiply_live(uint32_t tile) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, multiply_column, (FOURS, BY), tile, VectorMode::None));
}

ALWI void softmax_init() { MATH(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_init, (false))); }
template <uint32_t COUNT>
ALWI void softmax_live(uint32_t first) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, softmax_column, (FOURS, COUNT), first, VectorMode::None));
}

// After softmax_init(), like the next two.
ALWI void exp_live(uint32_t tile) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, exp_face, (FACE_STEPS), tile, LIVE_FACES));
}

template <uint32_t COUNT>
ALWI void weigh_live(uint32_t first) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, weigh_face, (FACE_STEPS, COUNT), first, LIVE_FACES));
}

template <uint32_t COUNT>
ALWI void gate_live(uint32_t first) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gate_face, (FACE_STEPS, COUNT), first, LIVE_FACES));
}

ALWI void tanh_init() { MATH((sfpu::tanh_constants())); }
// For `tile` and the next.
ALWI void tanh_live(uint32_t tile) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, tanh_pair_face, (FACE_STEPS), tile, LIVE_FACES));
}

// SFPU functions over the first ROWS rows of a tile only. Short tiles keep their rows at the top of
// faces 0 and 1, and a full SFPU pass over a tile costs 1-2 thousand cycles for exp, sigmoid or
// rsqrt, so the iterations follow the live rows.
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/softplus.h"

template <uint32_t ROWS>
constexpr VectorMode rows_mode() {
    return ROWS > 16 ? VectorMode::RC : VectorMode::R;
}
// Two iterations cover four rows of a face (half of the columns each).
template <uint32_t ROWS>
constexpr int rows_iters() {
    return ROWS >= 16 ? 8 : static_cast<int>((ROWS + 3) / 4 * 2);
}

template <uint32_t ROWS>
ALWI void silu_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, rows_iters<ROWS>()), idst, rows_mode<ROWS>()));
}

template <uint32_t ROWS>
ALWI void sigmoid_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sigmoid,
        (false, DST_ACCUM_MODE, rows_iters<ROWS>()),
        idst,
        rows_mode<ROWS>()));
}

template <uint32_t ROWS>
ALWI void rsqrt_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_rsqrt,
        (APPROX, rows_iters<ROWS>(), DST_ACCUM_MODE, false),
        idst,
        rows_mode<ROWS>()));
}

template <uint32_t ROWS>
ALWI void exp_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_exponential,
        (false, DST_ACCUM_MODE, false, rows_iters<ROWS>(), true),
        idst,
        rows_mode<ROWS>(),
        p_sfpu::kCONST_1_FP16B));
}

template <uint32_t ROWS>
ALWI void softplus_rows(uint32_t idst, uint32_t beta, uint32_t beta_recip, uint32_t threshold) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_softplus,
        (APPROX, DST_ACCUM_MODE, (rows_iters<ROWS>() + 1) / 2 * 2),  // two vectors per iteration
        idst,
        rows_mode<ROWS>(),
        beta,
        beta_recip,
        threshold));
}

template <uint32_t ROWS>
ALWI void max_rows(uint32_t idst, uint32_t value) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_unary_max_min,
        (true, APPROX, rows_iters<ROWS>()),
        idst,
        rows_mode<ROWS>(),
        value));
}

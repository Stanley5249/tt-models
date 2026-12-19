// Tiles (logit, bias) -> (sigmoid(logit) + bias, sigmoid(logit)) on the SFPU, for up to 16 rows.
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "rows.hpp"
#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"

namespace ckernel::sfpu {

template <int ITERATIONS>
inline void ranked_sigmoid_face() {
    for (int i = 0; i < ITERATIONS; ++i) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat y = sfpu_reciprocal_iter<2>(_sfpu_exp_fp32_accurate_(-x) + 1.0f);
        sfpi::dst_reg[0] = y + sfpi::vFloat(sfpi::dst_reg[32]);
        sfpi::dst_reg[32] = y;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

static_assert(TILE_H <= 16, "the rows are in the upper faces");
ALWI void ranked_sigmoid_init() { MATH(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_init, (false))); }
ALWI void ranked_sigmoid(uint32_t tile) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, ranked_sigmoid_face, ((TILE_H + 3) / 4 * 2), tile, VectorMode::R));
}

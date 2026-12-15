// Inkling's sigmoid uses the raw gate rather than the softcapped gate.
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void copy_inkling_gate(uint32_t src, uint32_t, uint32_t dst) {
    constexpr uint32_t STRIDE = 32;
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
        const sfpi::vFloat value = sfpi::dst_reg[src * STRIDE];
        sfpi::dst_reg[dst * STRIDE] = value;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
ALWI void inkling_copy_init() {
    MATH(SFPU_BINARY_INIT(unused));
}

ALWI void inkling_copy_gate(uint32_t src, uint32_t dst) {
    MATH(SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
        DST_SYNC_MODE, true, copy_inkling_gate, src, src, dst, VectorMode::RC));
}

template <uint32_t STEP, uint32_t UP, uint32_t RAW>
ALWI void inkling_activate(uint32_t count) {
    binop_with_scalar_tile_init();
    for (uint32_t t = 0; t < count; ++t) {
        mul_unary_tile(STEP * t, 0x3e800000);       // 1 / 4
        mul_unary_tile(STEP * t + UP, 0x3d23d70a);  // 1 / 25
    }
    tanh_tile_init();
    for (uint32_t t = 0; t < count; ++t) {
        tanh_tile(STEP * t);
        tanh_tile(STEP * t + UP);
    }
    binop_with_scalar_tile_init();
    for (uint32_t t = 0; t < count; ++t) {
        mul_unary_tile(STEP * t, 0x40800000);       // 4
        mul_unary_tile(STEP * t + UP, 0x41c80000);  // 25
    }
    sigmoid_tile_init();
    for (uint32_t t = 0; t < count; ++t) {
        sigmoid_tile(RAW + t);
    }
    mul_binary_tile_init();
    for (uint32_t t = 0; t < count; ++t) {
        mul_binary_tile(STEP * t, RAW + t, STEP * t);
        mul_binary_tile(STEP * t, STEP * t + UP, STEP * t);
    }
}
}  // namespace ckernel

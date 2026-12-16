// The gated activation of Inkling 2: a tanh(g / a) sigmoid(g) b tanh(u / b), times a weight per row.
//
// The weights carry the caps: the matmul gives g / GATE_CAP and u / b, and the down projection is
// scaled by a b. One SFPU pass does all of it, and only for the rows that exist: separate tile functions would
// always compute 32 rows with a load and a store per step.
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"

namespace ckernel::sfpu {

// tanh(|x|) / |x| up to 3.5, with a relative error below 0.0016. Beyond, the product with |x| exceeds 1.
constexpr float TANH_C[6] = {
    1.000862153783171f,
    0.017223316503656834f,
    -0.4631591823382982f,
    0.2624816056682864f,
    -0.06037722246613997f,
    0.005149572523573318f};

// The tiles lie `UP` and `WEIGHT` tiles behind the gate's. Each iteration computes 2 rows of 16 columns by halves.
template <uint32_t UP, uint32_t WEIGHT, int ITERATIONS>
inline void softcap_face(uint32_t cap_bits) {
    constexpr uint32_t STEP = 32;  // dest rows of a tile in units of an iteration
    const sfpi::vFloat cap = Converter::as_float(cap_bits);
    for (int i = 0; i < ITERATIONS; ++i) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[UP * STEP];
        a = sfpi::abs(a);
        b = sfpi::abs(b);
        sfpi::vFloat c = TANH_C[5];
        sfpi::vFloat p = c * a;
        sfpi::vFloat q = c * b;
        c = TANH_C[4];
        p = p + c;
        q = q + c;
        c = TANH_C[3];
        p = p * a + c;
        q = q * b + c;
        c = TANH_C[2];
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
        p = p * q;
        const sfpi::vFloat g = sfpi::dst_reg[0];
        q = sfpi::dst_reg[UP * STEP];
        p = sfpi::copysgn(p, q) * sfpi::copysgn(sfpi::vFloat(1.0f), g);
        // sigmoid
        const sfpi::vFloat bottom = _sfpu_exp_21f_bf16_<true>(-(g * cap)) + 1.0f;
        p = p * sfpu_reciprocal_iter<1>(bottom);
        sfpi::dst_reg[0] = p * sfpi::dst_reg[WEIGHT * STEP];
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

// gate = the activation of dest tiles `gate` and gate + UP, times tile gate + WEIGHT. ROWS: rows of a tile that count.
template <uint32_t UP, uint32_t WEIGHT, uint32_t ROWS>
ALWI void softcap_product(uint32_t gate) {
    constexpr bool UPPER = ROWS <= 16;  // the upper two faces are enough
    constexpr int ITERATIONS = UPPER ? (ROWS + 3) / 4 * 2 : 8;
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        softcap_face,
        (UP, WEIGHT, ITERATIONS),
        gate,
        UPPER ? VectorMode::R : VectorMode::RC,
        GATE_CAP));
}

ALWI void softcap_init() { MATH(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_init, (false))); }

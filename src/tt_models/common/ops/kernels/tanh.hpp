// A polynomial for tanh on the SFPU.
#pragma once
#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

// tanh(|x|) / |x| up to 3.5, with a relative error below 0.0016. Beyond, the product with |x| exceeds 1.
constexpr float TANH_C[6] = {
    1.000862153783171f,
    0.017223316503656834f,
    -0.4631591823382982f,
    0.2624816056682864f,
    -0.06037722246613997f,
    0.005149572523573318f};

sfpi_inline sfpi::vFloat tanh_of_absolute(const sfpi::vFloat a) {
    sfpi::vFloat p = a * TANH_C[5] + TANH_C[4];
    p = p * a + TANH_C[3];
    p = p * a + TANH_C[2];
    p = p * a + TANH_C[1];
    p = p * a + TANH_C[0];
    return sfpi::min(sfpi::vFloat(p * a), 1.0f);
}

}  // namespace ckernel::sfpu
#endif

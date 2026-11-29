// exp(-x) for soft-float cores.
#pragma once
#include <cstdint>

union FU32 {
    float f;
    uint32_t u;
};

// exp(-x) for x >= 0 as a float; the polynomial runs in fixed point, which is far quicker than soft floats.
FORCE_INLINE float exp_neg(float x) {
    FU32 v;
    v.f = x;
    const int32_t e = int32_t((v.u >> 23) & 0xFF) - 150;  // x = mantissa * 2^e
    const uint32_t mantissa = (v.u & 0x7FFFFFu) | 0x800000u;
    const int32_t shift = e + 24;  // to Q24
    if (shift > 8 || x > 60.0f) {  // far below what matters next to the others
        return 0.0f;
    }
    const uint32_t q = v.u == 0 ? 0 : (shift >= 0 ? mantissa << shift : (shift > -32 ? mantissa >> -shift : 0));
    const uint32_t y = uint32_t((uint64_t(q) * 1549082005u) >> 30);  // x * log2(e), Q24
    const uint32_t n = y >> 24;
    const uint32_t r = uint32_t((uint64_t(y & 0xFFFFFFu) * 744261118u) >> 24);  // fraction * ln 2, Q30
    constexpr uint32_t ONE = 1u << 30;
    uint32_t p = ONE;
    for (uint32_t k = 9; k > 0; --k) {  // e^-r = 1 - r / 1 * (1 - r / 2 * (1 - ...))
        constexpr uint32_t INV[10] = {0,         1073741824, 536870912, 357913941, 268435456,
                                      214748365, 178956971,  153391689, 134217728, 119304647};
        const uint32_t rp = uint32_t((uint64_t(r) * p) >> 30);
        p = ONE - uint32_t((uint64_t(rp) * INV[k]) >> 30);
    }
    FU32 s;
    s.u = uint32_t(127 - 30 - n) << 23;  // 2^-(30 + n)
    return float(p) * s.f;
}

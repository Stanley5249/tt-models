// exp(-x) for soft-float cores.
#pragma once
#include <cstdint>

union FU32 {
    float f;
    uint32_t u;
};

// exp(-x) for x >= 0 as p * 2^-(30 + n), with p in (2^29, 2^30]; returns false when the value is
// far below what matters next to the others. The polynomial runs in fixed point, which is far
// quicker than soft floats.
FORCE_INLINE bool exp_neg_parts(float x, uint32_t& p, uint32_t& n) {
    FU32 v;
    v.f = x;
    const int32_t e = int32_t((v.u >> 23) & 0xFF) - 150;  // x = mantissa * 2^e
    const uint32_t mantissa = (v.u & 0x7FFFFFu) | 0x800000u;
    const int32_t shift = e + 24;  // to Q24
    if (shift > 8 || x > 60.0f) {
        return false;
    }
    const uint32_t q = v.u == 0 ? 0 : (shift >= 0 ? mantissa << shift : (shift > -32 ? mantissa >> -shift : 0));
    const uint32_t y = uint32_t((uint64_t(q) * 1549082005u) >> 30);  // x * log2(e), Q24
    n = y >> 24;
    const uint32_t r = uint32_t((uint64_t(y & 0xFFFFFFu) * 744261118u) >> 24);  // fraction * ln 2, Q30
    constexpr uint32_t ONE = 1u << 30;
    p = ONE;
    for (uint32_t k = 9; k > 0; --k) {  // e^-r = 1 - r / 1 * (1 - r / 2 * (1 - ...))
        constexpr uint32_t INV[10] = {0,         1073741824, 536870912, 357913941, 268435456,
                                      214748365, 178956971,  153391689, 134217728, 119304647};
        const uint32_t rp = uint32_t((uint64_t(r) * p) >> 30);
        p = ONE - uint32_t((uint64_t(rp) * INV[k]) >> 30);
    }
    return true;
}

// exp(-x) for x >= 0 as a float.
FORCE_INLINE float exp_neg(float x) {
    uint32_t p, n;
    if (!exp_neg_parts(x, p, n)) {
        return 0.0f;
    }
    FU32 s;
    s.u = uint32_t(127 - 30 - n) << 23;  // 2^-(30 + n)
    return float(p) * s.f;
}

// The bf16 of v * 2^e, rounded to nearest even; 0 below the normal range.
FORCE_INLINE uint16_t fixed_bf16(uint64_t v, int32_t e) {
    if (v == 0) {
        return 0;
    }
    const int32_t msb = 63 - __builtin_clzll(v);
    int32_t exponent = msb + e + 127;
    uint32_t top;  // the 8 leading bits, rounded
    if (msb > 7) {
        const uint32_t drop = uint32_t(msb - 7);
        const uint64_t rest = v & ((uint64_t(1) << drop) - 1);
        const uint64_t half = uint64_t(1) << (drop - 1);
        top = uint32_t(v >> drop);
        if (rest > half || (rest == half && (top & 1u))) {
            if (++top == 0x100u) {
                top = 0x80u;
                ++exponent;
            }
        }
    } else {
        top = uint32_t(v << (7 - msb));
    }
    if (exponent <= 0) {
        return 0;
    }
    return uint16_t((uint32_t(exponent) << 7) | (top & 0x7Fu));
}

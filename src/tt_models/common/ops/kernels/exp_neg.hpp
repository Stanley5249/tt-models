// exp(-x) for soft-float cores.
#pragma once
#include <cstdint>

union FU32 {
    float f;
    uint32_t u;
};

// |x| in Q24 for a float's bits, truncated; at least 2^31 when |x| >= 128. Integer math: the cores
// have no FPU, and their soft floats are far slower.
FORCE_INLINE uint32_t q24_of(uint32_t bits) {
    const int32_t shift = int32_t((bits >> 23) & 0xFF) - 150 + 24;  // |x| = mantissa * 2^(shift - 24)
    const uint32_t mantissa = (bits & 0x7FFFFFu) | 0x800000u;
    if ((bits & 0x7FFFFFFFu) == 0 || shift <= -32) {
        return 0;
    }
    if (shift > 7) {
        return 0x80000000u;
    }
    return shift >= 0 ? mantissa << shift : mantissa >> -shift;
}

// exp(-x) for x = q * 2^-24 >= 0 as p * 2^-(30 + n), with p in (2^29, 2^30]; returns false when
// x > 60, far below what matters next to the others. The polynomial runs in fixed point.
FORCE_INLINE bool exp_neg_q24(uint32_t q, uint32_t& p, uint32_t& n) {
    if (q > (60u << 24)) {
        return false;
    }
    const uint32_t y = uint32_t((uint64_t(q) * 1549082005u) >> 30);  // x * log2(e), Q24
    n = y >> 24;
    const uint32_t r = uint32_t((uint64_t(y & 0xFFFFFFu) * 744261118u) >> 24);  // fraction * ln 2, Q30
    constexpr uint32_t ONE = 1u << 30;
    p = ONE;
    // unrolled, so that the constants are immediates: a load from L1 costs about 20 cycles
#pragma GCC unroll 9
    for (uint32_t k = 9; k > 0; --k) {  // e^-r = 1 - r / 1 * (1 - r / 2 * (1 - ...))
        constexpr uint32_t INV[10] = {0,         1073741824, 536870912, 357913941, 268435456,
                                      214748365, 178956971,  153391689, 134217728, 119304647};
        const uint32_t rp = uint32_t((uint64_t(r) * p) >> 30);
        p = ONE - uint32_t((uint64_t(rp) * INV[k]) >> 30);
    }
    return true;
}

// exp(-x) for x >= 0 as p * 2^-(30 + n): see `exp_neg_q24`.
FORCE_INLINE bool exp_neg_parts(float x, uint32_t& p, uint32_t& n) {
    FU32 v;
    v.f = x;
    return exp_neg_q24(q24_of(v.u), p, n);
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
    const uint32_t hi = uint32_t(v >> 32);  // 32-bit counts: the 64-bit one is a library call
    const int32_t msb = hi ? 63 - __builtin_clz(hi) : 31 - __builtin_clz(uint32_t(v));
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

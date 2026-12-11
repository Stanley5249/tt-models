// BFP rows: 16 bf16 values into one face row of a BF16, BFP8 or BFP4 tile in L1. A BFP face row (16 values) has an
// exponent of its own, so writing one changes no other row: the shared exponent is the largest of the 16, and each
// value rounds to nearest, ties to even, as tt-metal's packer of host tensors does (blockfloat_common.cpp).
#pragma once

#include "api/dataflow/dataflow_api.h"

namespace bfp_rows {

// bf16 bits b as a BFP value of MBITS mantissa bits (the sign above them) under the shared exponent e
template <uint32_t MBITS>
FORCE_INLINE uint32_t to_bfp(uint32_t b, uint32_t e) {
    const uint32_t exp = (b >> 7) & 0xff;
    if (exp == 0) {
        return 0;
    }
    constexpr uint32_t SHIFT = 24 - MBITS;
    constexpr uint32_t TIE = 1u << (SHIFT - 1);
    constexpr uint32_t MAX = (1u << MBITS) - 1;
    const uint32_t d = e - exp;
    uint32_t m = ((0x80u | (b & 0x7f)) << 16);  // the 24-bit mantissa with its hidden bit
    m = d > 31 ? 0 : m >> d;
    const uint32_t round = m & ((1u << SHIFT) - 1);
    uint32_t q = m >> SHIFT;
    if (round > TIE || (round == TIE && (q & 1))) {
        q += 1;
    }
    q = q > MAX ? MAX : q;
    return q ? (((b >> 15) & 1) << MBITS) | q : 0;
}

// the 16 bf16 values at src into face row fr of face f of the tile at t: ROW bytes of values per face row (32, 16
// or 8), EXP bytes of shared exponents before the faces (0 or 64), MBITS mantissa bits (7 or 3)
template <uint32_t ROW, uint32_t EXP, uint32_t MBITS>
FORCE_INLINE void put_row(uint32_t src, uint32_t t, uint32_t f, uint32_t fr) {
    constexpr uint32_t FACE = 16 * ROW;
    if constexpr (EXP == 0) {
        volatile tt_l1_ptr uint32_t* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
        volatile tt_l1_ptr uint32_t* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + f * FACE + fr * ROW);
        for (uint32_t i = 0; i < 8; ++i) {
            to[i] = from[i];
        }
    } else {
        volatile tt_l1_ptr uint16_t* v = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        uint32_t e = 0;
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t x = (v[i] >> 7) & 0xff;
            e = x > e ? x : e;
        }
        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(t)[f * 16 + fr] = uint8_t(e);
        volatile tt_l1_ptr uint8_t* out = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(t + EXP + f * FACE + fr * ROW);
        if constexpr (MBITS == 7) {
            for (uint32_t i = 0; i < 16; ++i) {
                out[i] = uint8_t(to_bfp<MBITS>(v[i], e));
            }
        } else {
            for (uint32_t i = 0; i < 8; ++i) {
                out[i] = uint8_t(to_bfp<MBITS>(v[2 * i], e) | (to_bfp<MBITS>(v[2 * i + 1], e) << 4));
            }
        }
    }
}

}  // namespace bfp_rows

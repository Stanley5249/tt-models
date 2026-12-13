// Sorted lists of (key, token) pairs in L1, largest key first; of equal keys the lowest token comes first.
#pragma once
#include <cstdint>

// monotone signed key of a float, and back
FORCE_INLINE int32_t fkey(uint32_t bits) { return (bits & 0x80000000u) ? int32_t(0x80000000u - bits) : int32_t(bits); }
FORCE_INLINE uint32_t fbits(int32_t key) { return key < 0 ? 0x80000000u - uint32_t(key) : uint32_t(key); }

constexpr int32_t LOWEST = int32_t(0x80000000u);

struct Pair {
    int32_t key;
    uint32_t token;
};

FORCE_INLINE bool before(int32_t k0, uint32_t t0, int32_t k1, uint32_t t1) { return k0 > k1 || (k0 == k1 && t0 < t1); }

// Put a pair that comes before the last one of a full list into its place. Returns the new last key.
FORCE_INLINE int32_t insert(volatile tt_l1_ptr Pair* list, uint32_t n, int32_t key, uint32_t token) {
    uint32_t p = n - 1;
    for (; p > 0; --p) {
        const int32_t k = list[p - 1].key;
        const uint32_t t = list[p - 1].token;
        if (!before(key, token, k, t)) {
            break;
        }
        list[p].key = k;
        list[p].token = t;
    }
    list[p].key = key;
    list[p].token = token;
    return list[n - 1].key;
}

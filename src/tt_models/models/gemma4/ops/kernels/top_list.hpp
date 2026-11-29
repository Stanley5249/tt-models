// The largest values of a stream, largest first; of equal values the one with the lowest id comes first.
#pragma once
#include <cstdint>

// monotone signed key of a float
FORCE_INLINE int32_t fkey(uint32_t bits) { return (bits & 0x80000000u) ? int32_t(0x80000000u - bits) : int32_t(bits); }

template <uint32_t N>
struct TopList {
    int32_t key[N];
    uint32_t bits[N], id[N];

    TopList() {
        for (uint32_t s = 0; s < N; ++s) {
            key[s] = int32_t(0x80000000u);
            bits[s] = 0xFF800000u;
            id[s] = 0xFFFFFFFFu;
        }
    }
    FORCE_INLINE void add(uint32_t value, uint32_t token) {
        const int32_t k = fkey(value);
        if (k < key[N - 1] || (k == key[N - 1] && token >= id[N - 1])) {
            return;
        }
        uint32_t p = N - 1;
        for (; p > 0 && (key[p - 1] < k || (key[p - 1] == k && id[p - 1] > token)); --p) {
            key[p] = key[p - 1];
            bits[p] = bits[p - 1];
            id[p] = id[p - 1];
        }
        key[p] = k;
        bits[p] = value;
        id[p] = token;
    }
};

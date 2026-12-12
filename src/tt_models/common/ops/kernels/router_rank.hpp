// Ranking of router logits, split over the cores of a router: every matmul core ranks the logits of
// its column tile for each token, and the token's top-k core merges those sorted lists. The K largest
// come out in descending order, ties by the smaller expert id first, as one ranking of all would give.
//
// A list is 2 * K words: the fp32 bits of its K largest, then their expert ids. Lists lie in the
// candidates buffer (CANDIDATES of the kernels) as [token of the top-k core][column tile][list]; the
// matmul cores stage theirs as [token][column tile][list].
#pragma once
#include <cstdint>
#include "rows.hpp"

// monotone signed key of a float
FORCE_INLINE int32_t fkey(uint32_t bits) { return (bits & 0x80000000u) ? int32_t(0x80000000u - bits) : int32_t(bits); }

constexpr int32_t NO_KEY = int32_t(0x80000000u);  // below every float's key

// The sorted list of the K largest of the n <= 32 logits of row `row` of the fp32 row tile `tile`,
// whose column j is expert first + j. With n < K, the list ends in NO_KEY entries.
template <uint32_t K>
FORCE_INLINE void rank_row(const uint32_t* tile, uint32_t row, uint32_t first, uint32_t n, volatile uint32_t* list) {
    int32_t key[K];
    uint32_t id[K], bits[K];
    uint32_t m = 0;
    int32_t floor = 0;  // key[K - 1] once the list is full
    for (uint32_t j0 = 0; j0 < n; j0 += 16) {
        const uint32_t* src = tile + face_row(row, j0 >> 4, 4) / 4;
        const uint32_t end = n - j0 < 16 ? n - j0 : 16;
        for (uint32_t i = 0; i < end; ++i) {
            const uint32_t b = src[i];
            const int32_t k = fkey(b);
            if (m == K && k <= floor) {
                continue;
            }
            uint32_t p = m < K ? m++ : K - 1;
            for (; p > 0 && key[p - 1] < k; --p) {
                key[p] = key[p - 1];
                id[p] = id[p - 1];
                bits[p] = bits[p - 1];
            }
            key[p] = k;
            id[p] = first + j0 + i;
            bits[p] = b;
            floor = key[K - 1];
        }
    }
    for (uint32_t s = 0; s < K; ++s) {
        list[s] = s < m ? bits[s] : 0xFF800000u;  // -inf
        list[K + s] = s < m ? id[s] : 0xFFFFu;
    }
}

// The K largest of the L sorted lists at `lists`, list l holding smaller ids than list l + 1.
template <uint32_t K, uint32_t L>
FORCE_INLINE void merge_lists(const uint32_t* lists, uint32_t* id, uint32_t* bits) {
    uint32_t head[L];
    int32_t key[L];
    for (uint32_t l = 0; l < L; ++l) {
        head[l] = 0;
        key[l] = fkey(lists[l * 2 * K]);
    }
    for (uint32_t s = 0; s < K; ++s) {
        uint32_t best = 0;
        for (uint32_t l = 1; l < L; ++l) {
            best = key[l] > key[best] ? l : best;  // strictly: a tie keeps the smaller ids
        }
        const uint32_t* list = lists + best * 2 * K;
        const uint32_t h = head[best]++;
        bits[s] = list[h];
        id[s] = list[K + h];
        key[best] = h + 1 < K ? fkey(list[h + 1]) : NO_KEY;
    }
}

// Ranks the rows [r0, r1) of this matmul core's logits tile and sends each list to the top-k core
// of its token: `cores` holds the NoC (x, y) of the top-k cores, each serving `per` tokens.
template <uint32_t K, uint32_t N_COLS, uint32_t N_RANKED>
FORCE_INLINE void send_lists(
    uint32_t tile, uint32_t candidates, uint32_t col, uint32_t r0, uint32_t r1, uint32_t per, uint32_t cores_arg) {
    const uint32_t first = col * 32;
    if (first >= N_RANKED) {
        return;
    }
    const uint32_t n = N_RANKED - first < 32 ? N_RANKED - first : 32;
    for (uint32_t t = r0; t < r1; ++t) {
        // staged at a place of its own: the writes of earlier lists may still be reading theirs
        const uint32_t o = t / per;
        const uint32_t stage = candidates + (t * N_COLS + col) * 8 * K;
        const uint32_t at = candidates + ((t - o * per) * N_COLS + col) * 8 * K;
        rank_row<K>(reinterpret_cast<const uint32_t*>(tile), t, first, n, reinterpret_cast<volatile uint32_t*>(stage));
        const uint32_t x = get_arg_val<uint32_t>(cores_arg + 2 * o), y = get_arg_val<uint32_t>(cores_arg + 2 * o + 1);
        noc_async_write(stage, get_noc_addr(x, y, at), 8 * K);
    }
}

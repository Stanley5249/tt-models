// QSA top-k of a prefill pass: per row, the TOPK groups of the largest scores, as `select` picks them (see
// qsa_select.cpp: ties at the threshold go to the lower groups), on one RISC-V per row.
//
// S [R, G] fp32 (TILE) holds each row's scores in group order (`prefill_scores`). Row r of the chunk is pass row
// SEL0 + r at position first + SEL0 + r (padding past `count`) and sees the groups g < (pos + 1) / 4. Non-negative
// floats order as unsigned integers (negative scores and -0.0 count as zero), so a radix select on the score bits
// picks the TOPK largest, with digits of bits 30-23 (the exponent), 22-15, 14-7 and 6-0.
//
// The RISC waits on every L1 access, so the row costs about its accesses per score. With more than TOPK visible
// groups, the row first takes a lower bound of its threshold from every STRIDE-th score: the score of rank
// SAMPLE_RANK among those samples. One load per score then keeps the scores at or above it (above zero when the bound
// is zero) as candidates, in group order. With at least TOPK candidates, they hold every selected group and every tie
// at the threshold, so the radix select over them alone is exact. With fewer and a zero bound, every candidate is
// taken and the lowest zero groups fill the rest; otherwise every visible group is a candidate. The radix select
// marks the taken groups in a bitmap, stops early when the candidates left are all taken or all equal, and the
// bitmap gives the ascending ids.
//
// Output: row SEL0 + r of `sel` (int32, row-major): the count, then the ascending group ids.
// compile-time args: [TOPK, SEG] + accessors (S, sel)
// runtime args: [S, sel, S_COLS, first, count, SEL0, first row, rows, KEYS]
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TOPK = get_compile_time_arg_val(0);
constexpr uint32_t SEG = get_compile_time_arg_val(1);
constexpr auto s_args = TensorAccessorArgs<2>();
constexpr auto sel_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
#ifndef CB_BASE
#define CB_BASE 0
#endif
constexpr uint32_t CB_WORK = CB_BASE;
constexpr uint32_t F32_TILE_BYTES = 4096;
constexpr uint32_t STAGE_COLS = 32;  // tile columns a batch of reads fetches
constexpr uint32_t STRIDE = 16;  // one score in STRIDE is a sample
constexpr uint32_t SAMPLE_RANK = TOPK / STRIDE + TOPK / (2 * STRIDE);
constexpr uint32_t PASSES = 4;
constexpr uint32_t SHIFT[PASSES] = {23, 15, 7, 0};
constexpr uint32_t BITS[PASSES] = {8, 8, 8, 7};

FORCE_INLINE uint32_t clean(uint32_t bits) { return (bits & 0x80000000u) ? 0 : bits; }

// The digit of the `want`-th largest key from a histogram: returns it and lowers `want` by the keys above it.
FORCE_INLINE uint32_t pick(const uint32_t* hist, uint32_t top, uint32_t& want) {
    uint32_t above = 0, d = top;
    for (;; --d) {
        if (above + hist[d] >= want || d == 0) {
            break;
        }
        above += hist[d];
    }
    want -= above;
    return d;
}

// A lower bound of the K-th largest of the n keys keys[j * STRIDE] (K <= n), exact unless every key with its prefix
// ranks within K.
FORCE_INLINE uint32_t kth(const uint32_t* keys, uint32_t n, uint32_t K, uint32_t* hist) {
    uint32_t prefix = 0, want = K;
    for (uint32_t pass = 0; pass < PASSES; ++pass) {
        const uint32_t sh = SHIFT[pass], top = (1u << BITS[pass]) - 1;
        for (uint32_t d = 0; d <= top; ++d) {
            hist[d] = 0;
        }
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t v = clean(keys[j * STRIDE]);
            if (pass == 0 || (v >> (sh + BITS[pass])) == prefix) {
                ++hist[(v >> sh) & top];
            }
        }
        const uint32_t d = pick(hist, top, want);
        prefix = (prefix << BITS[pass]) | d;
        if (hist[d] == want) {
            return prefix << sh;
        }
    }
    return prefix;
}

// The `want` largest keys of the candidates cand[0 .. m) (group ids in ascending order), ties to the lower groups,
// into the bitmap `taken`. Reorders cand.
FORCE_INLINE void radix(const uint32_t* keys, uint32_t* cand, uint32_t m, uint32_t want, uint32_t* hist, uint32_t* taken) {
    for (uint32_t d = 0; d < 256; ++d) {
        hist[d] = 0;
    }
    uint32_t ones = 0, zeros = ~0u;  // the OR and AND of the candidates
    for (uint32_t j = 0; j < m; ++j) {
        const uint32_t key = clean(keys[cand[j]]);
        ++hist[key >> SHIFT[0]];
        ones |= key;
        zeros &= key;
    }
    bool done = ones == zeros;
    for (uint32_t pass = 0; pass < PASSES && !done; ++pass) {
        const uint32_t sh = SHIFT[pass], top = (1u << BITS[pass]) - 1;
        const uint32_t digit = pick(hist, top, want);
        done = hist[digit] == want || pass + 1 == PASSES;
        const uint32_t next = pass + 1 < PASSES ? SHIFT[pass + 1] : 0;
        const uint32_t next_top = pass + 1 < PASSES ? (1u << BITS[pass + 1]) - 1 : 0;
        for (uint32_t d = 0; d < 256; ++d) {
            hist[d] = 0;
        }
        uint32_t kept = 0;
        ones = 0, zeros = ~0u;
        for (uint32_t j = 0; j < m; ++j) {
            const uint32_t c = cand[j];
            const uint32_t key = clean(keys[c]);
            const uint32_t dg = (key >> sh) & top;
            if (dg > digit) {
                taken[c >> 5] |= 1u << (c & 31);
            } else if (dg == digit) {
                cand[kept++] = c;
                ++hist[(key >> next) & next_top];
                ones |= key;
                zeros &= key;
            }
        }
        m = kept;
        done = done || ones == zeros;
    }
    // the candidates left tie, or are all taken (then want == m): the first `want` in group order
    for (uint32_t j = 0; j < want && j < m; ++j) {
        taken[cand[j] >> 5] |= 1u << (cand[j] & 31);
    }
}

void kernel_main() {
    const uint32_t s_addr = get_arg_val<uint32_t>(0);
    const uint32_t sel_addr = get_arg_val<uint32_t>(1);
    const uint32_t S_COLS = get_arg_val<uint32_t>(2);
    const int32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const uint32_t SEL0 = get_arg_val<uint32_t>(5);
    const uint32_t row0 = get_arg_val<uint32_t>(6);
    const uint32_t rows = get_arg_val<uint32_t>(7);
    const uint32_t KEYS = get_arg_val<uint32_t>(8);  // key capacity, a multiple of 32
    const auto s = TensorAccessor(s_args, s_addr, F32_TILE_BYTES);
    const auto sel = TensorAccessor(sel_args, sel_addr, SEG * 4);

    // L1: the keys, the candidates, the histogram, the bitmap of the taken groups, the output row
    const uint32_t keys_addr = get_write_ptr(CB_WORK);
    const uint32_t cand_addr = keys_addr + KEYS * 4;
    const uint32_t hist_addr = cand_addr + KEYS * 4;
    const uint32_t bits_addr = hist_addr + 256 * 4;
    const uint32_t out_addr = bits_addr + ((KEYS / 8 + 31) & ~31u);
    uint32_t* keys = reinterpret_cast<uint32_t*>(keys_addr);
    uint32_t* cand = reinterpret_cast<uint32_t*>(cand_addr);
    uint32_t* hist = reinterpret_cast<uint32_t*>(hist_addr);
    uint32_t* taken = reinterpret_cast<uint32_t*>(bits_addr);
    volatile tt_l1_ptr int32_t* out = reinterpret_cast<volatile tt_l1_ptr int32_t*>(out_addr);

    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t row = row0 + i;  // of S
        const uint32_t prow = SEL0 + row;  // of the pass
        const int32_t p = prow < count ? first + int32_t(prow) : -1;
        const uint32_t vis = p < 0 ? 0 : uint32_t(p + 1) / 4;
        const uint64_t dst = sel.get_noc_addr(prow);
        if (vis <= TOPK) {  // every visible group
            out[0] = vis;
            for (uint32_t g = 0; g < vis; ++g) {
                out[1 + g] = g;
            }
            noc_async_write(out_addr, dst, ((vis + 1) * 4 + 31) & ~31u);
            noc_async_write_barrier();
            continue;
        }

        // the row's scores into `keys`: per tile column, 16 in face 0 or 2 and 16 in face 1 or 3
        const uint32_t tile_row = row / 32;
        const uint32_t in_tile = ((row & 31) >> 4) * 2 * 1024 + (row & 15) * 64;
        const uint32_t cols = (vis + 31) / 32;
        for (uint32_t c0 = 0; c0 < cols; c0 += STAGE_COLS) {
            const uint32_t c1 = c0 + STAGE_COLS < cols ? c0 + STAGE_COLS : cols;
            for (uint32_t c = c0; c < c1; ++c) {
                const uint64_t src = s.get_noc_addr(tile_row * S_COLS + c) + in_tile;
                noc_async_read(src, keys_addr + c * 128, 64);
                noc_async_read(src + 1024, keys_addr + c * 128 + 64, 64);
            }
        }
        noc_async_read_barrier();
        __asm__ volatile("" ::: "memory");  // no load of `keys` before the reads land

        const uint32_t words = (vis + 31) / 32;
        for (uint32_t w = 0; w < words; ++w) {
            taken[w] = 0;
        }
        const uint32_t samples = vis / STRIDE;
        const uint32_t bound = samples > SAMPLE_RANK ? kth(keys, samples, SAMPLE_RANK, hist) : 0;
        // the candidates: one load per score, four at a time
        uint32_t m = 0;
        const uint32_t floor = bound ? bound : 1;  // above zero when the bound is zero
        uint32_t g = 0;
        for (; g + 4 <= vis; g += 4) {
            const uint32_t a = clean(keys[g]), b = clean(keys[g + 1]), c = clean(keys[g + 2]), d = clean(keys[g + 3]);
            if ((a >= floor) | (b >= floor) | (c >= floor) | (d >= floor)) {
                cand[m] = g;
                m += a >= floor;
                cand[m] = g + 1;
                m += b >= floor;
                cand[m] = g + 2;
                m += c >= floor;
                cand[m] = g + 3;
                m += d >= floor;
            }
        }
        for (; g < vis; ++g) {
            cand[m] = g;
            m += clean(keys[g]) >= floor;
        }
        if (m >= TOPK) {
            radix(keys, cand, m, TOPK, hist, taken);
        } else if (bound == 0) {  // every positive score, then the lowest zero groups
            for (uint32_t j = 0; j < m; ++j) {
                taken[cand[j] >> 5] |= 1u << (cand[j] & 31);
            }
            uint32_t need = TOPK - m;
            for (uint32_t z = 0; need; ++z) {
                if (clean(keys[z]) == 0) {
                    taken[z >> 5] |= 1u << (z & 31);
                    --need;
                }
            }
        } else {  // the bound was too high: every visible group
            for (uint32_t j = 0; j < vis; ++j) {
                cand[j] = j;
            }
            radix(keys, cand, vis, TOPK, hist, taken);
        }
        uint32_t n = 0;
        for (uint32_t w = 0; w < words; ++w) {
            uint32_t b = taken[w];
            while (b) {
                out[1 + n++] = w * 32 + __builtin_ctz(b);
                b &= b - 1;
            }
        }
        out[0] = n;
        noc_async_write(out_addr, dst, ((n + 1) * 4 + 31) & ~31u);
        noc_async_write_barrier();
    }
}

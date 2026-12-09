// QSA top-k of a prefill pass: per row, the TOPK groups of the largest scores, as `select` picks them (see
// qsa_select.cpp: ties at the threshold go to the lower groups), but on one RISC-V per row and with fewer passes over
// the scores.
//
// S [R, G] fp32 (TILE) holds each row's scores in group order (`prefill_scores`). Row r of the chunk is pass row
// SEL0 + r at position first + SEL0 + r (padding past `count`) and sees the groups g < (pos + 1) / 4. With more than
// TOPK of them, the row first estimates a lower bound of its threshold from every 16th score: the score of rank
// SAMPLE_RANK among those samples. The scores at or above it are the candidates, in group order; if there are at
// least TOPK, they hold every selected group and every tie at the threshold, so a radix select over them alone
// gives the exact selection. Otherwise every visible score is a candidate.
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
constexpr uint32_t STAGE_COLS = 32;  // tile columns staged per read barrier
constexpr uint32_t STRIDE = 16;  // one score in STRIDE is a sample
constexpr uint32_t SAMPLE_RANK = TOPK / STRIDE + TOPK / (2 * STRIDE);

// The K largest of n keys get(0 ..): on return, a key v is selected if v >> sh > prefix, or if v >> sh == prefix
// and it is among the first `want` such keys.
template <typename Get>
FORCE_INLINE void radix(Get get, uint32_t n, uint32_t K, uint32_t* hist, uint32_t& prefix, uint32_t& sh, uint32_t& want) {
    prefix = 0;
    want = K;
    sh = 32;
    for (uint32_t pass = 0; pass < 4; ++pass) {
        sh -= 8;
        for (uint32_t d = 0; d < 256; ++d) {
            hist[d] = 0;
        }
        if (pass == 0) {
            for (uint32_t k = 0; k < n; ++k) {
                ++hist[get(k) >> 24];
            }
        } else {
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t v = get(k);
                if ((v >> (sh + 8)) == prefix) {
                    ++hist[(v >> sh) & 255];
                }
            }
        }
        uint32_t above = 0, d = 255;
        for (;; --d) {
            if (above + hist[d] >= want || d == 0) {
                break;
            }
            above += hist[d];
        }
        prefix = (prefix << 8) | d;
        want -= above;
        if (hist[d] == want) {
            break;  // every key with this prefix is taken
        }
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
    const uint32_t KEYS = get_arg_val<uint32_t>(8);  // key capacity: S_COLS * 32
    const auto s = TensorAccessor(s_args, s_addr, F32_TILE_BYTES);
    const auto sel = TensorAccessor(sel_args, sel_addr, SEG * 4);

    // L1: staged score rows, the keys, the candidates, the histogram, the output row
    const uint32_t stage = get_write_ptr(CB_WORK);
    const uint32_t keys_addr = stage + STAGE_COLS * 128;
    const uint32_t cand_addr = keys_addr + KEYS * 4;
    const uint32_t hist_addr = cand_addr + KEYS * 4;
    const uint32_t out_addr = hist_addr + 256 * 4;
    uint32_t* keys = reinterpret_cast<uint32_t*>(keys_addr);
    uint32_t* cand = reinterpret_cast<uint32_t*>(cand_addr);
    uint32_t* hist = reinterpret_cast<uint32_t*>(hist_addr);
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

        // the row's scores: per tile column, 16 in face 0 or 2 and 16 in face 1 or 3
        const uint32_t tile_row = row / 32;
        const uint32_t in_tile = ((row & 31) >> 4) * 2 * 1024 + (row & 15) * 64;
        const uint32_t cols = (vis + 31) / 32;
        for (uint32_t c0 = 0; c0 < cols; c0 += STAGE_COLS) {
            const uint32_t c1 = c0 + STAGE_COLS < cols ? c0 + STAGE_COLS : cols;
            for (uint32_t c = c0; c < c1; ++c) {
                const uint64_t src = s.get_noc_addr(tile_row * S_COLS + c) + in_tile;
                noc_async_read(src, stage + (c - c0) * 128, 64);
                noc_async_read(src + 1024, stage + (c - c0) * 128 + 64, 64);
            }
            noc_async_read_barrier();
            const uint32_t* v = reinterpret_cast<const uint32_t*>(stage);
            const uint32_t n = (c1 * 32 < vis ? c1 * 32 : vis) - c0 * 32;
            uint32_t* k = keys + c0 * 32;
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t bits = v[j];
                k[j] = (bits & 0x80000000u) ? 0 : bits;  // -0.0 is zero
            }
        }

        // a lower bound of the threshold from the samples, then the candidates
        uint32_t prefix, sh, want;
        const uint32_t samples = vis / STRIDE;
        uint32_t m = 0;
        if (samples > SAMPLE_RANK) {
            radix([&](uint32_t j) { return keys[j * STRIDE]; }, samples, SAMPLE_RANK, hist, prefix, sh, want);
            const uint32_t bound = prefix << sh;
            for (uint32_t g = 0; g < vis; ++g) {
                cand[m] = g;
                m += keys[g] >= bound;
            }
        }
        if (m < TOPK) {
            for (uint32_t g = 0; g < vis; ++g) {
                cand[g] = g;
            }
            m = vis;
        }
        radix([&](uint32_t j) { return keys[cand[j]]; }, m, TOPK, hist, prefix, sh, want);
        uint32_t n = 0;
        for (uint32_t j = 0; j < m; ++j) {
            const uint32_t g = cand[j];
            const uint32_t key = keys[g] >> sh;
            if (key > prefix || (key == prefix && want)) {
                want -= key == prefix;
                out[1 + n++] = g;
            }
        }
        out[0] = n;
        noc_async_write(out_addr, dst, ((n + 1) * 4 + 31) & ~31u);
        noc_async_write_barrier();
    }
}

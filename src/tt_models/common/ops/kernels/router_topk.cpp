// Prefill ranks logits from memory and writes compact lists sorted by expert id.
// Decode (DECODE_SEM) gets one tile row from the matmul cores and writes dense weights.
// With CANDIDATES it merges their sorted lists (router_rank.hpp). Negative positions route nowhere.
// Only the first RANKED logits compete. With VALUES_AT they only rank: the softmax is over the logits
// that many columns to the right. With SIGMOIDS these hold the weights before the normalization, and SIGMOIDS matmul cores
// send tiles. GATE adds the shared expert at column RANKED last.
#include "api/dataflow/dataflow_api.h"
#include "exp_neg.hpp"
#include "router_rank.hpp"
#include "rows.hpp"

constexpr uint32_t CB_LOGITS = get_compile_time_arg_val(0);
constexpr uint32_t CB_SCRATCH = get_compile_time_arg_val(1);
constexpr uint32_t COLS = get_compile_time_arg_val(2);
constexpr uint32_t E = get_compile_time_arg_val(3);
constexpr uint32_t K = get_compile_time_arg_val(4);
// The first input is the positions for decode or the logits for prefill.
constexpr auto input_args = TensorAccessorArgs<5>();
constexpr auto s_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
constexpr auto o_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr uint32_t TB = F32_TILE;
#ifndef RANKED
#define RANKED E
#endif
#ifdef GATE
constexpr uint32_t K_OUT = K + 1;  // compact entries per token
#else
constexpr uint32_t K_OUT = K;
#endif
#ifndef DECODE_SEM
// A core owns whole units of 8 tokens of a page of 32 and writes each unit at once: a token's
// entries need not be a multiple of the DRAM write alignment, but 8 tokens' entries are.
constexpr uint32_t OUT_BYTES = 32 * 4 * K_OUT;
constexpr uint32_t UNIT_BYTES = 8 * 4 * K_OUT;
static_assert(UNIT_BYTES % 32 == 0, "a unit's entries start on the DRAM write alignment");
#else
constexpr uint32_t OUT_BYTES = 2 * E;
#endif

// floor(2^62 / d) for d in [2^30, 2^35), by shift and subtract: the cores have no divider for 64 bits.
FORCE_INLINE uint64_t recip62(uint64_t d) {
    uint64_t r = uint64_t(1) << 28, q = 0;  // 2^62 >> 34: the quotient has at most 34 bits
    for (int32_t b = 33; b >= 0; --b) {
        r <<= 1;
        if (r >= d) {
            r -= d;
            q |= uint64_t(1) << b;
        }
    }
    return q;
}

// The bf16 of the Q30 weight p / sum * 2^-n, times the bf16 `scale`, from `recip` = recip62(sum).
FORCE_INLINE uint16_t scaled_weight(uint32_t p, uint32_t n, uint64_t recip, uint16_t scale) {
    const uint32_t e = (scale >> 7) & 0xFFu;
    if (p == 0 || e == 0) {
        return 0;
    }
    const uint64_t w = (uint64_t(p) * recip) >> 24;  // p / sum * 2^38
    const uint16_t b = fixed_bf16(w * ((scale & 0x7Fu) | 0x80u), int32_t(e) - 127 - 7 - 38 - int32_t(n));
    return b | (scale & 0x8000u);
}

// A float logit in signed Q24, clamped to +-(2^31 - 1).
FORCE_INLINE int32_t signed_q24(uint32_t bits) {
    uint32_t q = q24_of(bits);
    q = q > 0x7FFFFFFFu ? 0x7FFFFFFFu : q;
    return (bits >> 31) ? -int32_t(q) : int32_t(q);
}

// The bf16 sigmoid of the shared expert's logit (column RANKED) of a token row: with e = exp(-|l|),
// e / (1 + e) for l < 0, else 1 / (1 + e).
FORCE_INLINE uint16_t shared_gate(const uint32_t* lg, uint32_t row) {
    constexpr uint32_t c = RANKED & 31;
    FU32 l;
    l.u = lg[((RANKED >> 5) * TB + face_row(row, c >> 4, 4)) / 4 + (c & 15)];
    const bool negative = l.u >> 31;
    l.u &= 0x7FFFFFFFu;
    uint32_t p = 0, n = 0;
    exp_neg_parts(l.f, p, n);
    const uint64_t recip = recip62((uint64_t(1) << 30) + (n < 32 ? p >> n : 0));
    if (negative) {
        return p == 0 ? 0 : fixed_bf16(uint64_t(p) * recip, -62 - int32_t(n));
    }
    return fixed_bf16(recip, -32);
}

void kernel_main() {
    const uint32_t input = get_arg_val<uint32_t>(0);
    const auto s_s = TensorAccessor(s_args, get_arg_val<uint32_t>(1), 2 * E);
    const auto s_o = TensorAccessor(o_args, get_arg_val<uint32_t>(2), OUT_BYTES);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);

    const uint32_t logits = get_write_ptr(CB_LOGITS);
    const uint32_t scale_addr = get_write_ptr(CB_SCRATCH);
    const uint32_t out_addr = scale_addr + 2 * E;
    noc_async_read(s_s.get_noc_addr(0), scale_addr, 2 * E);
#ifdef DECODE_SEM
    const uint32_t pos_addr = out_addr + OUT_BYTES;
    const auto s_p = TensorAccessor(input_args, input, 4 * TILE_H);
    noc_async_read(s_p.get_noc_addr(0), pos_addr, 4 * TILE_H);
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_addr);
    volatile tt_l1_ptr uint32_t* out32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_addr);
#else
    const auto s_l = TensorAccessor(input_args, input, TB);
#endif
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* scale = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scale_addr);
    volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_addr);
    // plain loads: the logits arrive before the semaphore or the read barrier, and a compiler barrier
    // keeps the loads after those
    const uint32_t* lg = reinterpret_cast<const uint32_t*>(logits);

#ifdef DECODE_SEM
    // a dense row is zero but for the entries of its token, which the loop clears again
    for (uint32_t j = 0; j < E / 2; ++j) {
        out32[j] = 0;
    }
#endif
#ifdef DECODE_SEM
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(DECODE_SEM));
#ifdef CANDIDATES
    noc_semaphore_wait(arrived, 2 * COLS);  // the writer and the reader of every matmul core
#else
#ifdef SIGMOIDS
    noc_semaphore_wait(arrived, SIGMOIDS);
#else
    noc_semaphore_wait(arrived, COLS);
#endif
#endif
    noc_semaphore_set(arrived, 0);
    asm volatile("" ::: "memory");
#else
    uint32_t loaded = 0xFFFFFFFFu;
#endif
    for (uint32_t t = first; t < first + count; ++t) {
#ifdef DECODE_SEM
        if (pos[t] < 0) {
            for (uint32_t j = 0; j < E / 2; ++j) {
                out32[j] = 0;
            }
            noc_async_write(out_addr, s_o.get_noc_addr(t), 2 * E);
            noc_async_write_barrier();
            continue;
        }
        const uint32_t row = t;
#else
        const uint32_t row_tile = t / TILE_H, row = t % TILE_H;
        if (row_tile != loaded) {
            for (uint32_t c = 0; c < COLS; ++c) {
                noc_async_read(s_l.get_noc_addr(row_tile * COLS + c), logits + c * TB, TB);
            }
            noc_async_read_barrier();
            asm volatile("" ::: "memory");
            loaded = row_tile;
        }
#endif
        uint32_t id[K], bits[K];
#ifdef CANDIDATES
        merge_lists<K, (RANKED + 31) / 32>(
            reinterpret_cast<const uint32_t*>(get_write_ptr(CANDIDATES) + (t - first) * COLS * 8 * K), id, bits);
#else
        // insertion into a descending list of the k best
        int32_t key[K];
        uint32_t n = 0;
        int32_t floor = 0;  // key[K - 1] once the list is full
        // 16 logits of a face row at a time, in expert order
        for (uint32_t j0 = 0; j0 < RANKED; j0 += 16) {
            const uint32_t* src = lg + ((j0 >> 5) * TB + face_row(row, (j0 >> 4) & 1, 4)) / 4;
            const uint32_t end = RANKED - j0 < 16 ? RANKED - j0 : 16;
            for (uint32_t i = 0; i < end; ++i) {
                const uint32_t b = src[i];
                const int32_t k = fkey(b);
                if (n == K && k <= floor) {
                    continue;
                }
                uint32_t p = n < K ? n++ : K - 1;
                for (; p > 0 && key[p - 1] < k; --p) {
                    key[p] = key[p - 1];
                    id[p] = id[p - 1];
                    bits[p] = bits[p - 1];
                }
                key[p] = k;
                id[p] = j0 + i;
                bits[p] = b;
                floor = key[K - 1];
            }
        }
#endif
        // the softmax of the k largest in fixed point: exp(l_s - l_0) = p_s * 2^-(30 + n_s), with
        // l_0 - l_s from the logits in Q24
#ifdef SIGMOIDS
        // Positive floats: p_s = mantissa * 2^6 and n_s = how far the exponent is below the largest one.
        uint32_t p[K], pn[K];
        uint32_t most = 0;
        for (uint32_t s = 0; s < K; ++s) {
            const uint32_t c = VALUES_AT + id[s];
            bits[s] = lg[((c >> 5) * TB + face_row(row, (c >> 4) & 1, 4)) / 4 + (c & 15)];
            most = bits[s] > most ? bits[s] : most;
        }
        uint64_t sum = 0;
        for (uint32_t s = 0; s < K; ++s) {
            p[s] = bits[s] == 0 ? 0 : ((bits[s] & 0x7FFFFFu) | 0x800000u) << 6;
            pn[s] = (most >> 23) - (bits[s] >> 23);
            sum += pn[s] < 32 ? p[s] >> pn[s] : 0;
        }
#else
#ifdef VALUES_AT
        int32_t top = int32_t(0x80000000u);
        for (uint32_t s = 0; s < K; ++s) {
            const uint32_t c = VALUES_AT + id[s];
            bits[s] = lg[((c >> 5) * TB + face_row(row, (c >> 4) & 1, 4)) / 4 + (c & 15)];
            const int32_t v = signed_q24(bits[s]);
            top = v > top ? v : top;
        }
#else
        const int32_t top = signed_q24(bits[0]);
#endif
        uint32_t p[K], pn[K];
        uint64_t sum = 0;  // Q30, at least 1 from the largest
        for (uint32_t s = 0; s < K; ++s) {
            if (!exp_neg_q24(uint32_t(top - signed_q24(bits[s])), p[s], pn[s])) {
                p[s] = pn[s] = 0;
            }
            sum += pn[s] < 32 ? p[s] >> pn[s] : 0;
        }
#endif
        const uint64_t recip = recip62(sum);
#ifndef DECODE_SEM
        // ascending expert order, by insertion
        for (uint32_t i = 1; i < K; ++i) {
            const uint32_t e = id[i], v = p[i], m = pn[i];
            uint32_t q = i;
            for (; q > 0 && id[q - 1] > e; --q) {
                id[q] = id[q - 1];
                p[q] = p[q - 1];
                pn[q] = pn[q - 1];
            }
            id[q] = e;
            p[q] = v;
            pn[q] = m;
        }
        volatile tt_l1_ptr uint16_t* entry = out + (t & 31) * 2 * K_OUT;
        for (uint32_t s = 0; s < K; ++s) {
            entry[s] = id[s];
            entry[K_OUT + s] = scaled_weight(p[s], pn[s], recip, scale[id[s]]);
        }
#ifdef GATE
        entry[K] = RANKED;
        entry[K_OUT + K] = shared_gate(lg, row);
#endif
        if ((t & 7) != 7) {
            continue;
        }
        const uint32_t unit = ((t & 31) >> 3) * UNIT_BYTES;
        noc_async_write(out_addr + unit, s_o.get_noc_addr(t >> 5) + unit, UNIT_BYTES);
#else
        for (uint32_t s = 0; s < K; ++s) {
            out[id[s]] = scaled_weight(p[s], pn[s], recip, scale[id[s]]);
        }
#ifdef GATE
        out[RANKED] = shared_gate(lg, row);
#endif
#ifdef LIST_AT
        // the selected experts: their number, then their ids
        static_assert(LIST_AT + K_OUT + 1 <= E && LIST_AT > RANKED, "the list fits the unused columns");
        out[LIST_AT] = K_OUT;
        for (uint32_t s = 0; s < K; ++s) {
            out[LIST_AT + 1 + s] = id[s];
        }
#ifdef GATE
        out[LIST_AT + 1 + K] = RANKED;
#endif
#endif
        noc_async_write(out_addr, s_o.get_noc_addr(t), 2 * E);
#endif
        noc_async_write_barrier();
#ifdef DECODE_SEM
        for (uint32_t s = 0; s < K; ++s) {
            out[id[s]] = 0;
        }
#ifdef GATE
        out[RANKED] = 0;
#endif
#ifdef LIST_AT
        for (uint32_t s = 0; s <= K_OUT; ++s) {
            out[LIST_AT + s] = 0;
        }
#endif
#endif
    }
}

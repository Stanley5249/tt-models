// Router top-k: per token row, ranks the fp32 router logits, takes the softmax of the k largest
// renormalized to sum 1 (the normalizer of the full softmax cancels), scales them by the
// per-expert scale, and writes a dense bf16 row with zeros for the other experts, or with COMPACT the
// k expert ids in ascending order (uint16) followed by their bf16 weights. With IN_PROGRAM the logits
// of the single tile row come from the router matmul cores of the same program. With RANKED only the
// first RANKED logits compete, and with GATE column RANKED of the output is the sigmoid of its logit:
// the weight of an always-selected shared expert, which COMPACT lists after the k others.
#include "api/dataflow/dataflow_api.h"
#include "exp_neg.hpp"
#include "rows.hpp"

constexpr uint32_t CB_LOGITS = get_compile_time_arg_val(0);
constexpr uint32_t CB_SCRATCH = get_compile_time_arg_val(1);
constexpr uint32_t COLS = get_compile_time_arg_val(2);
constexpr uint32_t E = get_compile_time_arg_val(3);
constexpr uint32_t K = get_compile_time_arg_val(4);
constexpr bool HAS_POS = get_compile_time_arg_val(5) == 1;
constexpr uint32_t POS_PAGE = get_compile_time_arg_val(6);
constexpr auto l_args = TensorAccessorArgs<7>();
constexpr auto s_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
constexpr auto o_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto p_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
constexpr uint32_t TB = F32_TILE;
#ifndef RANKED
#define RANKED E
#endif
#ifdef GATE
constexpr uint32_t K_OUT = K + 1;  // compact entries per token
#else
constexpr uint32_t K_OUT = K;
#endif
#ifdef COMPACT
// A core owns whole pages of 32 tokens and writes each at once: a token's entries need not be a
// multiple of the DRAM write alignment.
constexpr uint32_t OUT_BYTES = 32 * 4 * K_OUT;
#else
constexpr uint32_t OUT_BYTES = 2 * E;
#endif

FORCE_INLINE float bf16_to_f32(uint16_t b) {
    FU32 v;
    v.u = uint32_t(b) << 16;
    return v.f;
}

FORCE_INLINE uint16_t f32_to_bf16(float f) {  // round to nearest even
    FU32 v;
    v.f = f;
    return uint16_t((v.u + 0x7FFFu + ((v.u >> 16) & 1u)) >> 16);
}

// monotone signed key of a float
FORCE_INLINE int32_t fkey(uint32_t bits) { return (bits & 0x80000000u) ? int32_t(0x80000000u - bits) : int32_t(bits); }

// The bf16 sigmoid of the shared expert's logit (column RANKED) of a token row.
FORCE_INLINE uint16_t shared_gate(volatile tt_l1_ptr uint32_t* lg, uint32_t row) {
    constexpr uint32_t c = RANKED & 31;
    FU32 l;
    l.u = lg[((RANKED >> 5) * TB + face_row(row, c >> 4, 4)) / 4 + (c & 15)];
    const float e = exp_neg(l.f < 0.0f ? -l.f : l.f);  // exp(-|l|)
    return f32_to_bf16(l.f < 0.0f ? e / (1.0f + e) : 1.0f / (1.0f + e));
}

void kernel_main() {
    const auto s_l = TensorAccessor(l_args, get_arg_val<uint32_t>(0), TB);
    const auto s_s = TensorAccessor(s_args, get_arg_val<uint32_t>(1), 2 * E);
    const auto s_o = TensorAccessor(o_args, get_arg_val<uint32_t>(2), OUT_BYTES);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);

    const uint32_t logits = get_write_ptr(CB_LOGITS);
    const uint32_t scale_addr = get_write_ptr(CB_SCRATCH);
    const uint32_t out_addr = scale_addr + 2 * E;
    noc_async_read(s_s.get_noc_addr(0), scale_addr, 2 * E);
    const uint32_t pos_addr = out_addr + OUT_BYTES;
    if constexpr (HAS_POS) {
        const auto s_p = TensorAccessor(p_args, get_arg_val<uint32_t>(5), POS_PAGE);
        noc_async_read(s_p.get_noc_addr(0), pos_addr, POS_PAGE);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_addr);
    volatile tt_l1_ptr uint16_t* scale = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scale_addr);
    volatile tt_l1_ptr uint32_t* out32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_addr);
    volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_addr);
    volatile tt_l1_ptr uint32_t* lg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(logits);

#ifdef IN_PROGRAM
    uint32_t loaded = 0;
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(IN_PROGRAM));
    noc_semaphore_wait(arrived, COLS);
    noc_semaphore_set(arrived, 0);
#else
    uint32_t loaded = 0xFFFFFFFFu;
#endif
    for (uint32_t t = first; t < first + count; ++t) {
        if (HAS_POS && pos[t] < 0) {
            for (uint32_t j = 0; j < E / 2; ++j) {
                out32[j] = 0;
            }
            noc_async_write(out_addr, s_o.get_noc_addr(t), 2 * E);
            noc_async_write_barrier();
            continue;
        }
        const uint32_t row_tile = t / TILE_H, row = t % TILE_H;
        if (row_tile != loaded) {
            for (uint32_t c = 0; c < COLS; ++c) {
                noc_async_read(s_l.get_noc_addr(row_tile * COLS + c), logits + c * TB, TB);
            }
            noc_async_read_barrier();
            loaded = row_tile;
        }
        // insertion into a descending list of the k best
        int32_t key[K];
        uint32_t id[K], bits[K];
        uint32_t n = 0;
        int32_t floor = 0;  // key[K - 1] once the list is full
        // 16 logits of a face row at a time, in expert order
        for (uint32_t j0 = 0; j0 < RANKED; j0 += 16) {
            volatile tt_l1_ptr uint32_t* src = lg + ((j0 >> 5) * TB + face_row(row, (j0 >> 4) & 1, 4)) / 4;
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
        FU32 top;
        top.u = bits[0];
        float p[K];
        float sum = 0.0f;
        for (uint32_t s = 0; s < K; ++s) {
            FU32 v;
            v.u = bits[s];
            p[s] = exp_neg(top.f - v.f);
            sum += p[s];
        }
        const float norm = 1.0f / sum;
#ifdef COMPACT
        // ascending expert order, by insertion
        for (uint32_t i = 1; i < K; ++i) {
            const uint32_t e = id[i];
            const float v = p[i];
            uint32_t q = i;
            for (; q > 0 && id[q - 1] > e; --q) {
                id[q] = id[q - 1];
                p[q] = p[q - 1];
            }
            id[q] = e;
            p[q] = v;
        }
        volatile tt_l1_ptr uint16_t* entry = out + (t & 31) * 2 * K_OUT;
        for (uint32_t s = 0; s < K; ++s) {
            entry[s] = id[s];
            entry[K_OUT + s] = f32_to_bf16(p[s] * norm * bf16_to_f32(scale[id[s]]));
        }
#ifdef GATE
        entry[K] = RANKED;
        entry[K_OUT + K] = shared_gate(lg, row);
#endif
        if ((t & 31) != 31) {
            continue;
        }
        noc_async_write(out_addr, s_o.get_noc_addr(t >> 5), OUT_BYTES);
#else
        for (uint32_t j = 0; j < E / 2; ++j) {
            out32[j] = 0;
        }
        for (uint32_t s = 0; s < K; ++s) {
            out[id[s]] = f32_to_bf16(p[s] * norm * bf16_to_f32(scale[id[s]]));
        }
#ifdef GATE
        out[RANKED] = shared_gate(lg, row);
#endif
        noc_async_write(out_addr, s_o.get_noc_addr(t), 2 * E);
#endif
        noc_async_write_barrier();
    }
}

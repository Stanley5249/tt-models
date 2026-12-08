// GDN reader: assembles the convolution windows, reads the weights and the previous step's state,
// builds the constants, and lays out the token tiles and gates for the chunk.
#include "api/dataflow/dataflow_api.h"
#include "gdn.hpp"

constexpr auto proj_args = TensorAccessorArgs<NEXT_CT>();
constexpr auto hist_args = TensorAccessorArgs<proj_args.next_compile_time_args_offset()>();
constexpr auto state_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
constexpr auto kt_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
constexpr auto d_args = TensorAccessorArgs<kt_args.next_compile_time_args_offset()>();
constexpr auto g_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
constexpr auto cw_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
constexpr auto c_args = TensorAccessorArgs<cw_args.next_compile_time_args_offset()>();
constexpr auto meta_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();

constexpr uint16_t BF16_ONE = 0x3F80;
constexpr uint16_t BF16_NEG_ONE = 0xBF80;
constexpr uint32_t F32_ONE = 0x3F800000u;

FORCE_INLINE uint32_t proj_page(uint32_t h, uint32_t c) {
    const uint32_t kh = h / GROUP;
    if (c < D_T) {
        return Q0 + kh * D_T + c;
    }
    if (c < 2 * D_T) {
        return K0 + kh * D_T + c - D_T;
    }
    return V0 + h * D_T + c - 2 * D_T;
}

// Reads rows 0..T-1 of a full tile whose rows are equal into a short tile of `size`-byte elements.
template <typename Accessor>
FORCE_INLINE void read_rows(const Accessor& s, uint32_t page, uint32_t dst, uint32_t size) {
    const uint64_t src = s.get_noc_addr(page);
#if TILE_H == 32
    noc_async_read(src, dst, 1024 * size);
#else
    noc_async_read(src, dst, 16 * T * size);
    noc_async_read(src + 256 * size, dst + 16 * T * size, 16 * T * size);
#endif
}

// Copies the T rows of lane rows row0 .. of a bf16 tile of the step to a short tile of T rows.
FORCE_INLINE void copy_lane_rows(uint64_t src, uint32_t row0, uint32_t dst) {
    for (uint32_t f = 0; f < 2; ++f) {
        noc_async_read(src + step_row(row0, f), dst + face_row(0, f, 2), T * 32);
    }
}

// Copies rows [r0, r0 + n) of a bf16 tile to rows [d0, d0 + n) of a full bf16 tile, within one face row.
FORCE_INLINE void copy_face_rows(uint64_t src, uint32_t src_stride, uint32_t dst, uint32_t n) {
    for (uint32_t f = 0; f < 2; ++f) {
        noc_async_read(src + f * src_stride, dst + f * 512, n * 32);
    }
}

FORCE_INLINE void zero(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t i = 0; i < bytes; i += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, addr + i, MEM_ZEROS_SIZE);
    }
}

// Zeroes rows [r0, r1) of the top faces of a full fp32 tile.
FORCE_INLINE void zero_f32_rows(uint32_t tile, uint32_t r0, uint32_t r1) {
    if (r1 <= r0) {
        return;
    }
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t f = 0; f < 2; ++f) {
        noc_async_read(zeros, tile + f * 1024 + r0 * 64, (r1 - r0) * 64);
    }
}

FORCE_INLINE void set_bf16(uint32_t tile, uint32_t row, uint32_t col, uint16_t value) {
    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile)[full_tile_offset(row, col, 2) / 2] = value;
}

FORCE_INLINE void set_f32(uint32_t tile, uint32_t row, uint32_t col, uint32_t value) {
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile)[full_f32_word(row, col)] = value;
}

void kernel_main() {
    const uint32_t proj_addr = get_arg_val<uint32_t>(0);
    const uint32_t cw_addr = get_arg_val<uint32_t>(1);
    const uint32_t c_addr = get_arg_val<uint32_t>(2);
    const uint32_t meta_addr = get_arg_val<uint32_t>(3);
    const uint32_t h = get_arg_val<uint32_t>(4);
    const uint32_t lane0 = get_arg_val<uint32_t>(5);
    const uint32_t lane_step = get_arg_val<uint32_t>(6);
    constexpr uint32_t LANE_ARG0 = 7;

    const auto proj = TensorAccessor(proj_args, proj_addr, STEP_TILE);
    const auto cw = TensorAccessor(cw_args, cw_addr, CH * TAPS * BF16_TILE);
    const auto consts = TensorAccessor(c_args, c_addr, F32_FULL);
    const auto meta = TensorAccessor(meta_args, meta_addr, 32);

    for (uint32_t lane = lane0; lane < LANES; lane += lane_step) {
        const uint32_t arg = LANE_ARG0 + lane * LANE_ARGS;
        const auto hist = TensorAccessor(hist_args, get_arg_val<uint32_t>(arg), FULL_BF16_TILE);
        const auto state = TensorAccessor(state_args, get_arg_val<uint32_t>(arg + 1), F32_FULL);
        const auto kt = TensorAccessor(kt_args, get_arg_val<uint32_t>(arg + 2), FULL_BF16_TILE);
        const auto dp = TensorAccessor(d_args, get_arg_val<uint32_t>(arg + 3), F32_FULL);
        const auto gp = TensorAccessor(g_args, get_arg_val<uint32_t>(arg + 4), F32_FULL);
        const uint32_t row0 = lane * T;

        // how many tokens of the previous step continue this sequence, and whether it runs
        cb_reserve_back(CB_META, 1);
        const uint32_t meta_l1 = get_write_ptr(CB_META);
        noc_async_read(meta.get_noc_addr(lane), meta_l1, 32);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* meta_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1);
        const uint32_t a = meta_words[0];
        const uint32_t tp = meta_words[1];
        const uint32_t active = meta_words[2];
        cb_push_back(CB_META, 1);
        if (!active) {
            continue;
        }

        cb_reserve_back(CB_CW, CH * TAPS);
        noc_async_read(cw.get_noc_addr(head_page(h, 0, 1)), get_write_ptr(CB_CW), CH * TAPS * BF16_TILE);
        cb_reserve_back(CB_Z, D_T);
        {
            uint32_t p = get_write_ptr(CB_Z);
            for (uint32_t j = 0; j < D_T; ++j, p += BF16_TILE) {
                copy_lane_rows(proj.get_noc_addr(Z0 + h * D_T + j), row0, p);
            }
        }
        cb_reserve_back(CB_AB, 1);
        copy_lane_rows(proj.get_noc_addr(AB), row0, get_write_ptr(CB_AB));
        cb_reserve_back(CB_C, 2 + D_T);
        {
            uint32_t p = get_write_ptr(CB_C);
            for (uint32_t i = 0; i < 2 + D_T; ++i, p += F32_TILE) {
                read_rows(consts, i, p, 4);
            }
        }
        cb_reserve_back(CB_ONES, 1);
        {
            const uint32_t ones = get_write_ptr(CB_ONES);
            zero_l1(ones, FULL_BF16_TILE);
            for (uint32_t r = 0; r < 32; ++r) {
                set_full_one(ones, r, 0);
            }
        }

        // the convolution input of every channel tile: 3 history rows, then the new rows
        cb_reserve_back(CB_XEXT, CH);  // scratch, never pushed
        const uint32_t xext = get_write_ptr(CB_XEXT);
        for (uint32_t c = 0; c < CH; ++c) {
            const uint32_t dst = xext + c * FULL_BF16_TILE;
            copy_face_rows(hist.get_noc_addr(head_page(h, c, CH)) + a * 32, 512, dst, 3);
            const uint64_t src = proj.get_noc_addr(proj_page(h, c));
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(src + step_row(row0, f), dst + f * 512 + 3 * 32, T * 32);
            }
        }
        noc_async_read_barrier();
        // the window of tap tau: rows tau .. tau + T - 1
        cb_reserve_back(CB_XS, CH * TAPS);
        {
            uint32_t p = get_write_ptr(CB_XS);
            for (uint32_t c = 0; c < CH; ++c) {
                for (uint32_t tau = 0; tau < TAPS; ++tau, p += BF16_TILE) {
                    const uint64_t src = get_noc_addr(xext + c * FULL_BF16_TILE + tau * 32);
                    noc_async_read(src, p, T * 32);
                    noc_async_read(src + 512, p + T * 32, T * 32);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_XS, CH * TAPS);
        cb_push_back(CB_CW, CH * TAPS);
        cb_push_back(CB_ONES, 1);
        cb_push_back(CB_Z, D_T);
        cb_push_back(CB_AB, 1);
        cb_push_back(CB_C, 2 + D_T);
        // the window becomes the next step's history; only this core reads it
        for (uint32_t c = 0; c < CH; ++c) {
            noc_async_write(xext + c * FULL_BF16_TILE, hist.get_noc_addr(head_page(h, c, CH)), FULL_BF16_TILE);
        }

        // the previous step: state, K'^T, D' and G' (unused when no token was accepted)
        cb_reserve_back(CB_SX, S_T);
        {
            const uint32_t p = get_write_ptr(CB_SX);
            for (uint32_t k = 0; k < S_T; ++k) {
                noc_async_read(state.get_noc_addr(head_page(h, k, S_T)), p + k * F32_FULL, F32_FULL);
            }
        }
        cb_reserve_back(CB_KTP, D_T);
        cb_reserve_back(CB_PREV, D_T + 1);
        const uint32_t prev = get_write_ptr(CB_PREV);
        {
            const uint32_t p = get_write_ptr(CB_KTP);
            for (uint32_t i = 0; i < D_T; ++i) {
                noc_async_read(kt.get_noc_addr(head_page(h, i, D_T)), p + i * FULL_BF16_TILE, FULL_BF16_TILE);
                noc_async_read(dp.get_noc_addr(head_page(h, i, D_T)), prev + i * F32_FULL, F32_FULL);
            }
            noc_async_read(gp.get_noc_addr(head_page(h, 0, 1)), prev + D_T * F32_FULL, F32_FULL);
        }
        // constants and zeroed token tiles
        cb_reserve_back(CB_K, K_TILES);
        const uint32_t k_l1 = get_write_ptr(CB_K);
        zero(k_l1, K_TILES * FULL_BF16_TILE);
        cb_reserve_back(CB_TOKF, 2 * D_T);
        const uint32_t tokf = get_write_ptr(CB_TOKF);
        zero(tokf, 2 * D_T * FULL_BF16_TILE);
        cb_reserve_back(CB_GB, 2);
        const uint32_t gb = get_write_ptr(CB_GB);
        zero(gb, 2 * F32_FULL);
        noc_async_read_barrier();
        // D' keeps the rows of the accepted tokens, tp .. tp + a - 1
        if (a > 0) {
            for (uint32_t j = 0; j < D_T; ++j) {
                zero_f32_rows(prev + j * F32_FULL, 0, tp);
                zero_f32_rows(prev + j * F32_FULL, tp + a, 2 * tp);
            }
        }
        {
            const uint32_t l2s = k_l1 + K_L2S * FULL_BF16_TILE;
            const uint32_t l2t = k_l1 + K_L2T * FULL_BF16_TILE;
            const uint32_t ms = k_l1 + K_MS * FULL_BF16_TILE;
            const uint32_t sg = k_l1 + K_SG * FULL_BF16_TILE;
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t u = 0; u <= t; ++u) {
                    set_bf16(l2s, t, u, BF16_ONE);
                    set_bf16(l2s, T + t, u, BF16_NEG_ONE);
                    set_bf16(l2t, t, u, BF16_ONE);
                    set_bf16(ms, t, T + u, BF16_ONE);
                    if (u < t) {
                        set_bf16(ms, T + t, T + u, BF16_NEG_ONE);
                    }
                }
                set_bf16(sg, t, t, BF16_ONE);
                set_bf16(sg, T + t, T + t, BF16_NEG_ONE);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_SX, S_T);
        cb_push_back(CB_KTP, D_T);
        cb_push_back(CB_PREV, D_T + 1);
        cb_push_back(CB_K, K_TILES);

        // token tiles: [q; k] and [0; -v]
        cb_wait_front(CB_QKVN, CH);
        const uint32_t qkv = get_read_ptr(CB_QKVN);
        for (uint32_t j = 0; j < D_T; ++j) {
            const uint32_t qk = tokf + j * FULL_BF16_TILE;
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(get_noc_addr(qkv + j * BF16_TILE + face_row(0, f, 2)), qk + f * 512, T * 32);
                noc_async_read(
                    get_noc_addr(qkv + (D_T + j) * BF16_TILE + face_row(0, f, 2)), qk + f * 512 + T * 32, T * 32);
                volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    qkv + (2 * D_T + j) * BF16_TILE + face_row(0, f, 2));
                volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    tokf + (D_T + j) * FULL_BF16_TILE + f * 512 + T * 32);
                for (uint32_t w = 0; w < T * 8; ++w) {
                    out[w] = in[w] ^ 0x80008000u;
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_TOKF, 2 * D_T);
        cb_pop_front(CB_QKVN, CH);

        // gates: g in rows 0..T-1, [1; beta]
        cb_wait_front(CB_EGB, 2);
        {
            const uint32_t egb = get_read_ptr(CB_EGB);
            volatile tt_l1_ptr uint32_t* eg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(egb);
            volatile tt_l1_ptr uint32_t* be = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(egb + F32_TILE);
            for (uint32_t t = 0; t < T; ++t) {
                set_f32(gb, t, 0, eg[short_f32_word(t, h)]);
                set_f32(gb + F32_FULL, t, 0, F32_ONE);
                set_f32(gb + F32_FULL, T + t, 0, be[short_f32_word(t, HV + h)]);
            }
        }
        cb_push_back(CB_GB, 2);
        cb_pop_front(CB_EGB, 2);
    }
    noc_async_write_barrier();
}

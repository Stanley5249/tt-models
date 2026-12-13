// Worker: reads its residual columns and gamma tiles, then streams its weight block in the order of use.
#include "api/dataflow/dataflow_api.h"
#include "hyper.hpp"
#ifdef PREFETCHED
#include "../../../../common/ops/kernels/ring.hpp"
#endif

constexpr auto x_args = TensorAccessorArgs<NEXT_CT>();
constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto wi_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
constexpr auto g_args = TensorAccessorArgs<wi_args.next_compile_time_args_offset()>();
constexpr auto sel_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
constexpr uint32_t H_T = get_compile_time_arg_val(sel_args.next_compile_time_args_offset());  // tiles per stream

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_arg_val<uint32_t>(1);
    const uint32_t wi_addr = get_arg_val<uint32_t>(2);
    const uint32_t g_addr = get_arg_val<uint32_t>(3);
    const uint32_t sel_addr = get_arg_val<uint32_t>(4);
    const uint32_t w_addr = get_arg_val<uint32_t>(5);
    const uint32_t bank = get_arg_val<uint32_t>(6);
    const uint32_t w_offset = get_arg_val<uint32_t>(7);  // bytes into the bank
    const uint32_t q = get_arg_val<uint32_t>(8);

    // DRAM inputs first, one page per worker in its own bank: a DRAM read behind the weight streams
    // of the bank's workers waits for most of them. Gamma / S as K_T tiles of one row, which become
    // tiles of TILE_H equal rows in L1, and the S stream selectors with ones in column s.
    static_assert(TILE_H < 32, "a row tile of gamma keeps its two faces side by side");
    constexpr uint32_t G_ROW = 64;  // bytes of one row of a row tile
    const auto g = TensorAccessor(g_args, g_addr, K_T * G_ROW);
    cb_reserve_back(CB_G, K_T);
    noc_async_read(g.get_noc_addr(q), get_write_ptr(CB_G), K_T * G_ROW);
    const auto sel = TensorAccessor(sel_args, sel_addr, S * FULL_BF16_TILE);
    cb_reserve_back(CB_SEL, S);
    noc_async_read(sel.get_noc_addr(q), get_write_ptr(CB_SEL), S * FULL_BF16_TILE);
    const auto x = TensorAccessor(x_args, x_addr, BF16_TILE);
    cb_reserve_back(CB_X, K_T);
    uint32_t p = get_write_ptr(CB_X);
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t j = 0; j < NCOL; ++j, p += BF16_TILE) {
            noc_async_read(x.get_noc_addr(s * H_T + q * NCOL + j), p, BF16_TILE);
        }
    }
    if constexpr (INJECT) {
        const auto y = TensorAccessor(y_args, y_addr, BF16_TILE);
        cb_reserve_back(CB_Y, NCOL);
        p = get_write_ptr(CB_Y);
        for (uint32_t j = 0; j < NCOL; ++j, p += BF16_TILE) {
            noc_async_read(y.get_noc_addr(q * NCOL + j), p, BF16_TILE);
        }
        const auto wi = TensorAccessor(wi_args, wi_addr, BF16_TILE);
        cb_reserve_back(CB_WI, S);
        p = get_write_ptr(CB_WI);
        for (uint32_t s = 0; s < S; ++s, p += BF16_TILE) {
            noc_async_read(wi.get_noc_addr(s), p, BF16_TILE);
        }
    }
    // The weights stream behind the inputs, and compute takes them by slots. Issuing a large read
    // blocks while the bank is busy, so the inputs go to compute before any of it is issued.
    noc_async_read_barrier();
    if constexpr (TILE_H > 1) {
        // tile k's row from k * G_ROW to rows 0 .. TILE_H - 1 of tile k, from the last tile down, so
        // that no row is overwritten before its tile takes it
        const uint32_t base = get_write_ptr(CB_G);
        for (uint32_t k = K_T; k-- > 0;) {
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + k * G_ROW);
            uint32_t row[16];
            for (uint32_t i = 0; i < 16; ++i) {
                row[i] = src[i];
            }
            for (uint32_t f = 0; f < 2; ++f) {
                for (uint32_t r = 0; r < TILE_H; ++r) {
                    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        base + k * BF16_TILE + face_row(r, f, 2));
                    for (uint32_t i = 0; i < 8; ++i) {
                        dst[i] = row[f * 8 + i];
                    }
                }
            }
        }
    }
    cb_push_back(CB_G, K_T);
    cb_push_back(CB_X, K_T);
    if constexpr (INJECT) {
        cb_push_back(CB_Y, NCOL);
        cb_push_back(CB_WI, S);
    }
    cb_push_back(CB_SEL, S);
#ifdef PREFETCHED
    Ring ring = make_ring(9);
    ring.feed(W_CB, W_SLOTS);
    noc_async_atomic_barrier();
#else
    const uint64_t w_src = get_noc_addr_from_bank_id<true>(bank, w_addr + w_offset);
    cb_reserve_back(W_CB, W_SLOTS * SLOT);
    const uint32_t w_dst = get_write_ptr(W_CB);
    for (uint32_t i = 0; i < W_SLOTS; ++i) {
        noc_async_read_set_trid(i + 1);
        noc_async_read(w_src + i * SLOT * W_TILE, w_dst + i * SLOT * W_TILE, SLOT * W_TILE);
    }
    noc_async_read_set_trid(0);
    for (uint32_t i = 0; i < W_SLOTS; ++i) {
        noc_async_read_barrier_with_trid(i + 1);
        cb_push_back(W_CB, SLOT);
    }
#endif
}

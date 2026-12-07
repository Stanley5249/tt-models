// Worker: reads its residual columns, gamma tiles and weight block.
#include "api/dataflow/dataflow_api.h"
#include "hyper.hpp"

constexpr auto x_args = TensorAccessorArgs<NEXT_CT>();
constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto wi_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
constexpr auto g_args = TensorAccessorArgs<wi_args.next_compile_time_args_offset()>();
constexpr uint32_t H_T = get_compile_time_arg_val(g_args.next_compile_time_args_offset());  // tiles per stream

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_arg_val<uint32_t>(1);
    const uint32_t wi_addr = get_arg_val<uint32_t>(2);
    const uint32_t g_addr = get_arg_val<uint32_t>(3);
    const uint32_t w_addr = get_arg_val<uint32_t>(4);
    const uint32_t bank = get_arg_val<uint32_t>(5);
    const uint32_t w_offset = get_arg_val<uint32_t>(6);  // bytes into the bank
    const uint32_t q = get_arg_val<uint32_t>(7);

    // Weights first: they take longest.
    cb_reserve_back(CB_W, WD_T + WU_T);
    const uint32_t w_dst = get_write_ptr(CB_W);
    const uint64_t w_src = get_noc_addr_from_bank_id<true>(bank, w_addr + w_offset);
    noc_async_read_set_trid(1);
    noc_async_read(w_src, w_dst, WD_T * W_TILE);
    noc_async_read_set_trid(2);
    noc_async_read(w_src + WD_T * W_TILE, w_dst + WD_T * W_TILE, WU_T * W_TILE);
    noc_async_read_set_trid(0);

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
    // gamma: full 32-row tiles with equal rows, of which TILE_H are needed
    const auto g = TensorAccessor(g_args, g_addr, FULL_BF16_TILE);
    cb_reserve_back(CB_G, K_T);
    p = get_write_ptr(CB_G);
    for (uint32_t i = 0; i < K_T; ++i, p += BF16_TILE) {
        const uint64_t src = g.get_noc_addr(q * K_T + i);
#if TILE_H == 32
        noc_async_read(src, p, BF16_TILE);
#else
        noc_async_read(src, p, 32 * TILE_H);
        noc_async_read(src + 512, p + 32 * TILE_H, 32 * TILE_H);
#endif
    }
    noc_async_read_barrier_with_trid(0);
    cb_push_back(CB_X, K_T);
    if constexpr (INJECT) {
        cb_push_back(CB_Y, NCOL);
        cb_push_back(CB_WI, S);
    }
    cb_push_back(CB_G, K_T);
    noc_async_read_barrier_with_trid(1);
    cb_push_back(CB_W, WD_T);
    noc_async_read_barrier_with_trid(2);
    cb_push_back(CB_W, WU_T);
}

// Worker: reads its residual columns and gamma tiles, then streams its weight block in the order of use.
#include "api/dataflow/dataflow_api.h"
#include "hyper.hpp"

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
    // of the bank's workers waits for most of them. Gamma / S as K_T tiles of TILE_H equal rows, and
    // the S stream selectors with ones in column s.
    const auto g = TensorAccessor(g_args, g_addr, K_T * BF16_TILE);
    cb_reserve_back(CB_G, K_T);
    noc_async_read(g.get_noc_addr(q), get_write_ptr(CB_G), K_T * BF16_TILE);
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
    // The weights stream behind the inputs; compute takes them in three parts. Issuing a large read
    // blocks while the bank is busy, so the inputs go to compute before any of it is issued.
    const uint64_t w_src = get_noc_addr_from_bank_id<true>(bank, w_addr + w_offset);
    cb_reserve_back(CB_W, WD_T + WU_T);
    const uint32_t w_dst = get_write_ptr(CB_W);
    constexpr uint32_t part[3] = {0, K_T * PASS0, WD_T};
    constexpr uint32_t end[3] = {K_T * PASS0, WD_T, WD_T + WU_T};
    const auto issue = [&](uint32_t i) {
        noc_async_read_set_trid(i + 1);
        noc_async_read(w_src + part[i] * W_TILE, w_dst + part[i] * W_TILE, (end[i] - part[i]) * W_TILE);
    };
    noc_async_read_barrier();
    cb_push_back(CB_G, K_T);
    cb_push_back(CB_X, K_T);
    if constexpr (INJECT) {
        cb_push_back(CB_Y, NCOL);
        cb_push_back(CB_WI, S);
    }
    cb_push_back(CB_SEL, S);
    issue(0);
    issue(1);
    issue(2);
    noc_async_read_set_trid(0);
    for (uint32_t i = 0; i < 3; ++i) {
        noc_async_read_barrier_with_trid(i + 1);
        cb_push_back(CB_W, end[i] - part[i]);
    }
}

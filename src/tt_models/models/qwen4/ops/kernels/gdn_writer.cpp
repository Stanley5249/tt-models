// GDN writer: stores the folded state and what the next step folds in (K^T, D, G), hands the
// output rows back to compute as short tiles, and writes the normed output.
#include "api/dataflow/dataflow_api.h"
#include "gdn.hpp"

constexpr auto state_args = TensorAccessorArgs<NEXT_CT>();
constexpr auto kt_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
constexpr auto d_args = TensorAccessorArgs<kt_args.next_compile_time_args_offset()>();
constexpr auto g_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
constexpr auto out_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t state_addr = get_arg_val<uint32_t>(0);
    const uint32_t kt_addr = get_arg_val<uint32_t>(1);
    const uint32_t d_addr = get_arg_val<uint32_t>(2);
    const uint32_t g_addr = get_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(4);
    const uint32_t h = get_arg_val<uint32_t>(5);
    const auto state = TensorAccessor(state_args, state_addr, F32_FULL);
    const auto kt = TensorAccessor(kt_args, kt_addr, FULL_BF16_TILE);
    const auto dp = TensorAccessor(d_args, d_addr, F32_FULL);
    const auto gp = TensorAccessor(g_args, g_addr, F32_FULL);
    const auto out = TensorAccessor(out_args, out_addr, BF16_TILE);

    // compute packs CB_S once and never moves it here, so its write pointer is the base
    cb_wait_front(CB_SIG, 1);
    {
        const uint32_t s = get_write_ptr(CB_S);
        for (uint32_t k = 0; k < S_T; ++k) {
            noc_async_write(s + k * F32_FULL, state.get_noc_addr(head_page(h, k, S_T)), F32_FULL);
        }
    }
    cb_pop_front(CB_SIG, 1);

    cb_wait_front(CB_GW, 1);
    noc_async_write(get_read_ptr(CB_GW), gp.get_noc_addr(head_page(h, 0, 1)), F32_FULL);
    cb_wait_front(CB_KT, D_T);
    {
        const uint32_t p = get_read_ptr(CB_KT);
        for (uint32_t i = 0; i < D_T; ++i) {
            noc_async_write(p + i * FULL_BF16_TILE, kt.get_noc_addr(head_page(h, i, D_T)), FULL_BF16_TILE);
        }
    }

    // [G o; D]: D for the next step, rows 0..T-1 to compute as short tiles
    cb_wait_front(CB_D, D_T);
    const uint32_t d = get_read_ptr(CB_D);
    for (uint32_t j = 0; j < D_T; ++j) {
        noc_async_write(d + j * F32_FULL, dp.get_noc_addr(head_page(h, j, D_T)), F32_FULL);
    }
    cb_reserve_back(CB_O, D_T);
    {
        const uint32_t o = get_write_ptr(CB_O);
        for (uint32_t j = 0; j < D_T; ++j) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(get_noc_addr(d + j * F32_FULL + f * 1024), o + j * F32_TILE + face_row(0, f, 4), T * 64);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_O, D_T);

    cb_wait_front(CB_OUT, D_T);
    uint32_t p = get_read_ptr(CB_OUT);
    for (uint32_t j = 0; j < D_T; ++j, p += BF16_TILE) {
        noc_async_write(p, out.get_noc_addr(h * D_T + j), BF16_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(CB_OUT, D_T);
    cb_pop_front(CB_D, D_T);
    cb_pop_front(CB_KT, D_T);
    cb_pop_front(CB_GW, 1);
}

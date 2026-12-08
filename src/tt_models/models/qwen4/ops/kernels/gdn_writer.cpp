// GDN writer: stores the folded state and what the next step folds in (K^T, D, G), hands the
// output rows back to compute as short tiles, and writes the normed output. A lane that does not
// run gets zero output rows.
#include "api/dataflow/dataflow_api.h"
#include "gdn.hpp"

constexpr auto state_args = TensorAccessorArgs<NEXT_CT>();
constexpr auto kt_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
constexpr auto d_args = TensorAccessorArgs<kt_args.next_compile_time_args_offset()>();
constexpr auto g_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
constexpr auto out_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
constexpr auto meta_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t meta_addr = get_arg_val<uint32_t>(1);
    const uint32_t h = get_arg_val<uint32_t>(2);
    const uint32_t lane0 = get_arg_val<uint32_t>(3);
    const uint32_t lane_step = get_arg_val<uint32_t>(4);
    // per lane: hist, state, kt, d, g (hist unused)
    constexpr uint32_t LANE_ARG0 = 5;
    const auto out = TensorAccessor(out_args, out_addr, STEP_TILE);
    const auto meta = TensorAccessor(meta_args, meta_addr, 32);

    for (uint32_t lane = lane0; lane < LANES; lane += lane_step) {
        const uint32_t arg = LANE_ARG0 + lane * LANE_ARGS;
        const auto state = TensorAccessor(state_args, get_arg_val<uint32_t>(arg + 1), F32_FULL);
        const auto kt = TensorAccessor(kt_args, get_arg_val<uint32_t>(arg + 2), FULL_BF16_TILE);
        const auto dp = TensorAccessor(d_args, get_arg_val<uint32_t>(arg + 3), F32_FULL);
        const auto gp = TensorAccessor(g_args, get_arg_val<uint32_t>(arg + 4), F32_FULL);
        const uint32_t row0 = lane * T;

        // whether the lane runs: the third word of its meta page
        cb_reserve_back(CB_WMETA, 1);  // scratch, never pushed
        const uint32_t scratch = get_write_ptr(CB_WMETA);
        noc_async_read(meta.get_noc_addr(lane), scratch, 32);
        noc_async_read_barrier();
        const uint32_t active = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[2];
        if (!active) {
            for (uint32_t j = 0; j < D_T; ++j) {
                const uint64_t dst = out.get_noc_addr(h * D_T + j);
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_write(MEM_ZEROS_BASE, dst + step_row(row0, f), T * 32);
                }
            }
            noc_async_write_barrier();
            continue;
        }

        // compute packs CB_S once per lane, a whole ring, so its write pointer stays the base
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
                    noc_async_read(
                        get_noc_addr(d + j * F32_FULL + f * 1024), o + j * F32_TILE + face_row(0, f, 4), T * 64);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_O, D_T);

        cb_wait_front(CB_OUT, D_T);
        uint32_t p = get_read_ptr(CB_OUT);
        for (uint32_t j = 0; j < D_T; ++j, p += BF16_TILE) {
            const uint64_t dst = out.get_noc_addr(h * D_T + j);
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_write(p + face_row(0, f, 2), dst + step_row(row0, f), T * 32);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, D_T);
        cb_pop_front(CB_D, D_T);
        cb_pop_front(CB_KT, D_T);
        cb_pop_front(CB_GW, 1);
    }
}

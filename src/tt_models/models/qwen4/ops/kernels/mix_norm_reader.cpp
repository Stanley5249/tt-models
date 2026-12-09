// mix_norm reader: per unit, the injection weight, x (and y) in chunks, then gamma in chunks.
#include "api/dataflow/dataflow_api.h"
#include "mix_prefill.hpp"

constexpr bool INJECT = get_compile_time_arg_val(0);
constexpr uint32_t H_T = get_compile_time_arg_val(1);
constexpr uint32_t RT = get_compile_time_arg_val(2);  // tile rows of T
constexpr uint32_t CH = get_compile_time_arg_val(3);
constexpr auto x_args = TensorAccessorArgs<4>();
constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto w_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
constexpr auto g_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
constexpr auto sel_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

template <typename A>
FORCE_INLINE void read_chunk(uint32_t cb, const A& src, uint32_t first) {
    cb_reserve_back(cb, CH);
    uint32_t dst = get_write_ptr(cb);
    for (uint32_t i = 0; i < CH; ++i, dst += TB) {
        noc_async_read(src.get_noc_addr(first + i), dst, TB);
    }
    noc_async_read_barrier();
    cb_push_back(cb, CH);
}

void kernel_main() {
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), TB);
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(1), TB);
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(2), TB);
    const auto g = TensorAccessor(g_args, get_arg_val<uint32_t>(3), TB);
    const auto sel = TensorAccessor(sel_args, get_arg_val<uint32_t>(4), TB);
    const uint32_t first = get_arg_val<uint32_t>(5);
    const uint32_t count = get_arg_val<uint32_t>(6);

    cb_reserve_back(CB_SEL, 1);
    noc_async_read(sel.get_noc_addr(0), get_write_ptr(CB_SEL), TB);
    noc_async_read_barrier();
    cb_push_back(CB_SEL, 1);

    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t s = u / RT, r = u % RT;
        if constexpr (INJECT) {
            cb_reserve_back(CB_W, 1);
            noc_async_read(w.get_noc_addr(u), get_write_ptr(CB_W), TB);
            noc_async_read_barrier();
            cb_push_back(CB_W, 1);
            for (uint32_t j = 0; j < H_T; j += CH) {
                read_chunk(CB_X, x, u * H_T + j);
                read_chunk(CB_Y, y, r * H_T + j);
            }
        } else {
            for (uint32_t j = 0; j < H_T; j += CH) {
                read_chunk(CB_X2, x, u * H_T + j);
            }
        }
        for (uint32_t j = 0; j < H_T; j += CH) {
            read_chunk(CB_G, g, s * H_T + j);
        }
    }
}

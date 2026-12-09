// mix_norm writer: per unit, the residual (with INJECT) into x2 [1, S, T, H], then xn into its
// stream's columns of xn [1, 1, T, S * H].
#include "api/dataflow/dataflow_api.h"
#include "mix_prefill.hpp"

constexpr bool INJECT = get_compile_time_arg_val(0);
constexpr uint32_t H_T = get_compile_time_arg_val(1);
constexpr uint32_t RT = get_compile_time_arg_val(2);
constexpr uint32_t CH = get_compile_time_arg_val(3);
constexpr uint32_t S = get_compile_time_arg_val(4);
constexpr auto x2_args = TensorAccessorArgs<5>();
constexpr auto xn_args = TensorAccessorArgs<x2_args.next_compile_time_args_offset()>();

template <typename A>
FORCE_INLINE void write_chunk(uint32_t cb, const A& dst, uint32_t first) {
    cb_wait_front(cb, CH);
    uint32_t src = get_read_ptr(cb);
    for (uint32_t i = 0; i < CH; ++i, src += TB) {
        noc_async_write(src, dst.get_noc_addr(first + i), TB);
    }
    noc_async_writes_flushed();
    cb_pop_front(cb, CH);
}

void kernel_main() {
    const auto x2 = TensorAccessor(x2_args, get_arg_val<uint32_t>(0), TB);
    const auto xn = TensorAccessor(xn_args, get_arg_val<uint32_t>(1), TB);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t s = u / RT, r = u % RT;
        if constexpr (INJECT) {
            for (uint32_t j = 0; j < H_T; j += CH) {
                write_chunk(CB_X2OUT, x2, u * H_T + j);
            }
        }
        for (uint32_t j = 0; j < H_T; j += CH) {
            write_chunk(CB_XN, xn, (r * S + s) * H_T + j);
        }
    }
    noc_async_write_barrier();
}

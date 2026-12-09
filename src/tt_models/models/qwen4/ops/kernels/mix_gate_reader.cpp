// mix_gate reader: per unit (r, CJ column tiles from j0), the S streams of u, then of xn.
#include "api/dataflow/dataflow_api.h"
#include "mix_prefill.hpp"

constexpr uint32_t H_T = get_compile_time_arg_val(0);
constexpr uint32_t S = get_compile_time_arg_val(1);
constexpr uint32_t CJ = get_compile_time_arg_val(2);
constexpr auto u_args = TensorAccessorArgs<3>();
constexpr auto n_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();

template <typename A>
FORCE_INLINE void read_streams(uint32_t cb, const A& src, uint32_t r, uint32_t j0) {
    cb_reserve_back(cb, S * CJ);
    uint32_t dst = get_write_ptr(cb);
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t i = 0; i < CJ; ++i, dst += TB) {
            noc_async_read(src.get_noc_addr((r * S + s) * H_T + j0 + i), dst, TB);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb, S * CJ);
}

void kernel_main() {
    const auto u = TensorAccessor(u_args, get_arg_val<uint32_t>(0), TB);
    const auto n = TensorAccessor(n_args, get_arg_val<uint32_t>(1), TB);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    constexpr uint32_t PER_ROW = H_T / CJ;
    for (uint32_t k = first; k < first + count; ++k) {
        const uint32_t r = k / PER_ROW, j0 = k % PER_ROW * CJ;
        read_streams(CB_U, u, r, j0);
        read_streams(CB_N, n, r, j0);
    }
}

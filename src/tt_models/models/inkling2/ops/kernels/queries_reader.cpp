// Reads a head's queries, its r and the score scales (see heads.hpp).
// compile-time args: heads.hpp's + accessors (x, tau). runtime args: [x, tau, first page of the queries, page of r]
#include "heads.hpp"
#include "ones.hpp"

constexpr auto x_args = TensorAccessorArgs<3>();
constexpr auto t_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
using Words = volatile tt_l1_ptr uint32_t*;

void kernel_main() {
    const auto s_x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), SHORT);
    const auto s_tau = TensorAccessor(t_args, get_arg_val<uint32_t>(1));
    const uint32_t page = get_arg_val<uint32_t>(2);
    cb_reserve_back(CB_X, DT + 1);
    const uint32_t x = get_write_ptr(CB_X), raw = get_write_ptr(CB_RAW);
    for (uint32_t d = 0; d < DT; ++d) {
        noc_async_read(s_x.get_noc_addr(page + d), x + d * SHORT, SHORT);
    }
    noc_async_read(s_x.get_noc_addr(get_arg_val<uint32_t>(3)), x + DT * SHORT, SHORT);
    if (FLAG) {
        noc_async_read(s_tau.get_noc_addr(0), raw, 128);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X, DT + 1);
    if (FLAG) {
        cb_reserve_back(CB_TAU, 1);
        for (uint32_t row = 0; row < ROWS; ++row) {
            reinterpret_cast<Words>(get_write_ptr(CB_TAU))[row * 16] = reinterpret_cast<Words>(raw)[row];
        }
        cb_push_back(CB_TAU, 1);
    }
    push_ones(CB_ONES);
}

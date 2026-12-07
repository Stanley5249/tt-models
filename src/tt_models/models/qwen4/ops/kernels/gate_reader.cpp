// Gate: reads this core's column tiles of x and of the gate g (tile G0 on of its tensor).
#include "api/dataflow/dataflow_api.h"
#include "rows.hpp"

constexpr uint32_t G0 = get_compile_time_arg_val(0);
constexpr auto x_args = TensorAccessorArgs<1>();
constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

void kernel_main() {
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), BF16_TILE);
    const auto g = TensorAccessor(g_args, get_arg_val<uint32_t>(1), BF16_TILE);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    cb_reserve_back(0, count);
    cb_reserve_back(1, count);
    uint32_t px = get_write_ptr(0), pg = get_write_ptr(1);
    for (uint32_t i = 0; i < count; ++i, px += BF16_TILE, pg += BF16_TILE) {
        noc_async_read(x.get_noc_addr(first + i), px, BF16_TILE);
        noc_async_read(g.get_noc_addr(G0 + first + i), pg, BF16_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(0, count);
    cb_push_back(1, count);
}

// Gate: writes this core's output column tiles.
#include "api/dataflow/dataflow_api.h"
#include "rows.hpp"

constexpr auto o_args = TensorAccessorArgs<0>();

void kernel_main() {
    const auto o = TensorAccessor(o_args, get_arg_val<uint32_t>(0), BF16_TILE);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    cb_wait_front(2, count);
    uint32_t p = get_read_ptr(2);
    for (uint32_t i = 0; i < count; ++i, p += BF16_TILE) {
        noc_async_write(p, o.get_noc_addr(first + i), BF16_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(2, count);
}

// Writes tiles to consecutive pages. compile-time args: accessor (out). runtime args: [out, first page, count]
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_OUT = 16;
constexpr auto args = TensorAccessorArgs<0>();

void kernel_main() {
    const uint32_t bytes = get_tile_size(CB_OUT);
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), bytes);
    const uint32_t first = get_arg_val<uint32_t>(1), count = get_arg_val<uint32_t>(2);
    cb_wait_front(CB_OUT, count);
    for (uint32_t i = 0; i < count; ++i) {
        noc_async_write(get_read_ptr(CB_OUT) + i * bytes, out.get_noc_addr(first + i), bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(CB_OUT, count);
}

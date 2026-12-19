// Writes some width tiles of the live rows. compile-time args: [ROWS, EACH] + accessor (out)
// runtime args: [out, first width tile]
#include "api/dataflow/dataflow_api.h"
#include "convolve.hpp"

constexpr uint32_t SHORT = get_compile_time_arg_val(0) * 64;
constexpr uint32_t EACH = get_compile_time_arg_val(1);
constexpr auto args = TensorAccessorArgs<2>();

void kernel_main() {
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), SHORT);
    const uint32_t first = get_arg_val<uint32_t>(1);
    cb_wait_front(CB_OUT, EACH);
    for (uint32_t i = 0; i < EACH; ++i) {
        noc_async_write(get_read_ptr(CB_OUT) + i * SHORT, out.get_noc_addr(first + i), SHORT);
    }
    noc_async_write_barrier();
}

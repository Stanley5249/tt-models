// Writes the output, a width tile after the other.
// compile-time args: [WIDTH, T] + accessor (out). runtime args: [out, first width tile, count]
#include "api/dataflow/dataflow_api.h"
#include "convolve.hpp"

constexpr uint32_t WIDTH = get_compile_time_arg_val(0);
constexpr uint32_t T = get_compile_time_arg_val(1);
constexpr auto args = TensorAccessorArgs<2>();
constexpr uint32_t BF16 = 2048;

void kernel_main() {
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), BF16);
    const uint32_t first = get_arg_val<uint32_t>(1), count = get_arg_val<uint32_t>(2);
    for (uint32_t c = first; c < first + count; ++c) {
        cb_wait_front(CB_OUT, T);
        for (uint32_t t = 0; t < T; ++t) {
            noc_async_write(get_read_ptr(CB_OUT) + t * BF16, out.get_noc_addr(t * WIDTH + c), BF16);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, T);
    }
}

// Pair reduce adder: writes the sums.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t N = get_compile_time_arg_val(0);
constexpr auto out_args = TensorAccessorArgs<4>();
constexpr uint32_t TB = 2048;

void kernel_main() {
    const auto s_out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), TB);
    const uint32_t first = get_arg_val<uint32_t>(1);
    for (uint32_t i = 0; i < N; ++i) {
        cb_wait_front(16, 1);
        noc_async_write(get_read_ptr(16), s_out.get_noc_addr(first + i), TB);
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
    }
    noc_async_write_barrier();
}

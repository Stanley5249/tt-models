// Sum over layers: writes the summed token rows.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ROW = get_compile_time_arg_val(0);
constexpr uint32_t STEP = get_compile_time_arg_val(1);
constexpr auto o_args = TensorAccessorArgs<2>();
constexpr uint32_t TILES = STEP * ROW / 2048;

void kernel_main() {
    const auto s = TensorAccessor(o_args, get_arg_val<uint32_t>(0), ROW);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    for (uint32_t t = first; t < first + count; t += STEP) {
        cb_wait_front(16, TILES);
        const uint32_t src = get_read_ptr(16);
        for (uint32_t i = 0; i < STEP; ++i) {
            noc_async_write(src + i * ROW, s.get_noc_addr(t + i), ROW);
        }
        noc_async_writes_flushed();
        cb_pop_front(16, TILES);
    }
    noc_async_write_barrier();
}

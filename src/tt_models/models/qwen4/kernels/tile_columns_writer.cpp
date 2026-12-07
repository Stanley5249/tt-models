#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TILES = get_compile_time_arg_val(2);
constexpr auto out_args = TensorAccessorArgs<3>();

void kernel_main() {
    constexpr uint32_t tile_bytes = 2048;
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_absolute_logical_y() * get_compile_time_arg_val(0) + get_absolute_logical_x();
    constexpr uint32_t stride = get_compile_time_arg_val(1);
    for (uint32_t col = first; col < TILES; col += stride) {
        cb_wait_front(16, 1);
        noc_async_write(get_read_ptr(16), out.get_noc_addr(col), tile_bytes);
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
}

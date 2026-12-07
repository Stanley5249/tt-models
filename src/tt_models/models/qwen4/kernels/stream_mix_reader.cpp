#include "api/dataflow/dataflow_api.h"

constexpr uint32_t STREAMS = get_compile_time_arg_val(2);
constexpr uint32_t COLUMNS = get_compile_time_arg_val(3);
constexpr uint32_t ROWS = get_compile_time_arg_val(4);
constexpr auto x_args = TensorAccessorArgs<5>();
constexpr auto gate_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

void kernel_main() {
    constexpr uint32_t tile_bytes = 2048;
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    const auto gates = TensorAccessor(gate_args, get_common_arg_val<uint32_t>(1), tile_bytes);
    const uint32_t first = get_absolute_logical_y() * get_compile_time_arg_val(0) + get_absolute_logical_x();
    constexpr uint32_t stride = get_compile_time_arg_val(1);
    for (uint32_t tile = first; tile < ROWS * COLUMNS; tile += stride) {
        cb_reserve_back(0, STREAMS);
        cb_reserve_back(1, STREAMS);
        const uint32_t x_dst = get_write_ptr(0);
        const uint32_t gate_dst = get_write_ptr(1);
        const uint32_t col = tile % COLUMNS;
        const uint32_t row = tile / COLUMNS;
        for (uint32_t s = 0; s < STREAMS; ++s) {
            const uint32_t page = (row * STREAMS + s) * COLUMNS + col;
            noc_async_read(x.get_noc_addr(page), x_dst + s * tile_bytes, tile_bytes);
            noc_async_read(gates.get_noc_addr(page), gate_dst + s * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(0, STREAMS);
        cb_push_back(1, STREAMS);
    }
}

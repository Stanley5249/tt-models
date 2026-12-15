// Stream one gate/up pair and one output per tile on each worker.
#include "api/dataflow/dataflow_api.h"

#ifdef READER
constexpr auto g_args = TensorAccessorArgs<0>();
constexpr auto u_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t bytes = get_tile_size(0);
    const auto gate = TensorAccessor(g_args, get_arg_val<uint32_t>(0), bytes);
    const auto up = TensorAccessor(u_args, get_arg_val<uint32_t>(1), bytes);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    for (uint32_t i = 0; i < count; i += 2) {
        const uint32_t chunk = i + 1 < count ? 2 : 1;
        cb_reserve_back(0, chunk);
        cb_reserve_back(1, chunk);
        const uint32_t gate_ptr = get_write_ptr(0), up_ptr = get_write_ptr(1);
        for (uint32_t j = 0; j < chunk; ++j) {
            noc_async_read(gate.get_noc_addr(first + i + j), gate_ptr + j * bytes, bytes);
            noc_async_read(up.get_noc_addr(first + i + j), up_ptr + j * bytes, bytes);
        }
        noc_async_read_barrier();
        cb_push_back(0, chunk);
        cb_push_back(1, chunk);
    }
}
#else
constexpr auto o_args = TensorAccessorArgs<0>();

void kernel_main() {
    const uint32_t bytes = get_tile_size(16);
    const auto out = TensorAccessor(o_args, get_arg_val<uint32_t>(0), bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    for (uint32_t i = first; i < first + count; ++i) {
        cb_wait_front(16, 1);
        noc_async_write(get_read_ptr(16), out.get_noc_addr(i), bytes);
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
    }
    noc_async_write_barrier();
}
#endif

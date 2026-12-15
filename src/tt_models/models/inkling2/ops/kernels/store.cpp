// Copies the key or value tiles of a prefill pass into the ring of their sequence.
// compile-time args: [TILE_BYTES, DT, RING, CB] + accessors (source, cache)
// runtime args: [source, cache, first page of the slot, position tile, rows, first (head, row), count]
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t BYTES = get_compile_time_arg_val(0);
constexpr uint32_t DT = get_compile_time_arg_val(1);
constexpr uint32_t RING = get_compile_time_arg_val(2);
constexpr uint32_t CB = get_compile_time_arg_val(3);
constexpr auto src_args = TensorAccessorArgs<4>();
constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

void kernel_main() {
    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0), BYTES);
    const auto dst = TensorAccessor(dst_args, get_arg_val<uint32_t>(1), BYTES);
    const uint32_t slot = get_arg_val<uint32_t>(2);
    const uint32_t position = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    const uint32_t first = get_arg_val<uint32_t>(5);
    const uint32_t count = get_arg_val<uint32_t>(6);
    const uint32_t l1 = get_write_ptr(CB);
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t to = slot + (u / rows * RING + (position + u % rows) % RING) * DT;
        for (uint32_t d = 0; d < DT; ++d) {
            noc_async_read(src.get_noc_addr(u * DT + d), l1 + d * BYTES, BYTES);
        }
        noc_async_read_barrier();
        for (uint32_t d = 0; d < DT; ++d) {
            noc_async_write(l1 + d * BYTES, dst.get_noc_addr(to + d), BYTES);
        }
        noc_async_write_barrier();
    }
}

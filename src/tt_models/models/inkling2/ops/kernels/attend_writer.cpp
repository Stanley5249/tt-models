// Prefill attention: values in, results out (see attend.hpp).
// compile-time args: attend.hpp's, then [RING, TILE_BYTES of values] + accessors (v, ones, out)
// runtime args: [v, ones, out, first page of the slot, position tile, rows, first unit, units]
#include "api/dataflow/dataflow_api.h"
#include "attend.hpp"

constexpr uint32_t RING = get_compile_time_arg_val(6);
constexpr uint32_t VB = get_compile_time_arg_val(7);
constexpr auto v_args = TensorAccessorArgs<8>();
constexpr auto one_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
constexpr auto o_args = TensorAccessorArgs<one_args.next_compile_time_args_offset()>();
constexpr uint32_t BF16 = 2048;
constexpr uint32_t DEPTH = 2;  // chunks that CB_V holds

void kernel_main() {
    const auto s_v = TensorAccessor(v_args, get_arg_val<uint32_t>(0), VB);
    const auto s_one = TensorAccessor(one_args, get_arg_val<uint32_t>(1), VB);
    const auto s_o = TensorAccessor(o_args, get_arg_val<uint32_t>(2), BF16);
    const uint32_t slot = get_arg_val<uint32_t>(3);
    const uint32_t position = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_arg_val<uint32_t>(5);
    const uint32_t first = get_arg_val<uint32_t>(6);
    const uint32_t units = get_arg_val<uint32_t>(7);

    // The tiles of ones stay: the chunks of the buffer lie at fixed places.
    const uint32_t base = get_write_ptr(CB_V);
    for (uint32_t t = 0; t < DEPTH * CHUNK; ++t) {
        noc_async_read(s_one.get_noc_addr(0), base + (t * VT + DT) * VB, VB);
    }
    noc_async_read_barrier();
    for (uint32_t u = first; u < first + units; ++u) {
        const uint32_t kv = u / rows, row = u % rows;
        const Keys keys = keys_of(position + row);
        for (uint32_t k = keys.lo; k < keys.hi;) {
            const uint32_t end = chunk_end(keys, k);
            cb_reserve_back(CB_V, VT * CHUNK);
            const uint32_t l1 = get_write_ptr(CB_V);
            for (uint32_t j = k; j < end; ++j) {
                const uint32_t page = slot + (kv * RING + j % RING) * DT;
                for (uint32_t d = 0; d < DT; ++d) {
                    noc_async_read(s_v.get_noc_addr(page + d), l1 + ((j - k) * VT + d) * VB, VB);
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_V, VT * CHUNK);
            k = end;
        }
        for (uint32_t h = 0; h < HEADS; ++h) {
            cb_wait_front(CB_OUT, DT);
            const uint32_t out = get_read_ptr(CB_OUT);
            const uint32_t page = ((kv * HEADS + h) * rows + row) * DT;
            for (uint32_t d = 0; d < DT; ++d) {
                noc_async_write(out + d * BF16, s_o.get_noc_addr(page + d), BF16);
            }
            noc_async_write_barrier();
            cb_pop_front(CB_OUT, DT);
        }
    }
}

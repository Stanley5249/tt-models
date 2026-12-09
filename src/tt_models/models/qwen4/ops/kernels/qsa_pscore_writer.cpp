// QSA prefill scores, writer: the unit's score tiles to tile row `out row` of sums [R, G] fp32, columns k0 ...
// compile-time args: accessors (sums); runtime args: [sums, out row, first key tile, key tiles, G_TILES]
#include "api/dataflow/dataflow_api.h"

constexpr auto s_args = TensorAccessorArgs<0>();
constexpr uint32_t CB_OUT = 2, F32_TILE = 4096;

void kernel_main() {
    const auto sums = TensorAccessor(s_args, get_arg_val<uint32_t>(0), F32_TILE);
    const uint32_t row = get_arg_val<uint32_t>(1);
    const uint32_t k0 = get_arg_val<uint32_t>(2);
    const uint32_t kn = get_arg_val<uint32_t>(3);
    const uint32_t GT = get_arg_val<uint32_t>(4);
    for (uint32_t t = k0; t < k0 + kn; ++t) {
        cb_wait_front(CB_OUT, 1);
        noc_async_write(get_read_ptr(CB_OUT), sums.get_noc_addr(row * GT + t), F32_TILE);
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, 1);
    }
}

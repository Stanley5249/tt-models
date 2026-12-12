// Sum over layers: reads STEP token rows of every layer per step. The compute kernel adds layers in
// pairs, so an odd count gets a layer of zeros.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t TOKENS = get_compile_time_arg_val(1);
constexpr uint32_t ROW = get_compile_time_arg_val(2);   // bytes of a token row
constexpr uint32_t STEP = get_compile_time_arg_val(3);  // token rows per step
constexpr auto s_args = TensorAccessorArgs<4>();
constexpr uint32_t TILES = STEP * ROW / 2048;
constexpr uint32_t PAIRED = (LAYERS + 1) & ~1u;

void kernel_main() {
    const auto s = TensorAccessor(s_args, get_arg_val<uint32_t>(0), ROW);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    for (uint32_t t = first; t < first + count; t += STEP) {
        cb_reserve_back(0, PAIRED * TILES);
        uint32_t dst = get_write_ptr(0);
        for (uint32_t l = 0; l < LAYERS; ++l) {
            for (uint32_t i = 0; i < STEP; ++i, dst += ROW) {
                noc_async_read(s.get_noc_addr(l * TOKENS + t + i), dst, ROW);
            }
        }
        if constexpr (PAIRED != LAYERS) {
            for (uint32_t i = 0; i < STEP * ROW; i += MEM_ZEROS_SIZE) {
                const uint32_t n = STEP * ROW - i < MEM_ZEROS_SIZE ? STEP * ROW - i : MEM_ZEROS_SIZE;
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + i, n);
            }
        }
        noc_async_read_barrier();
        cb_push_back(0, PAIRED * TILES);
    }
}

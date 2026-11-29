// Sum over layers: reads 4 token rows (11 tiles worth of raw bf16) of every layer per step.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t TOKENS = get_compile_time_arg_val(1);
constexpr uint32_t ROW = get_compile_time_arg_val(2);   // bytes of a token row
constexpr uint32_t STEP = get_compile_time_arg_val(3);  // token rows per step
constexpr auto s_args = TensorAccessorArgs<4>();
constexpr uint32_t TILES = STEP * ROW / 2048;

void kernel_main() {
    const auto s = TensorAccessor(s_args, get_arg_val<uint32_t>(0), ROW);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    for (uint32_t t = first; t < first + count; t += STEP) {
        cb_reserve_back(0, LAYERS * TILES);
        uint32_t dst = get_write_ptr(0);
        for (uint32_t l = 0; l < LAYERS; ++l) {
            for (uint32_t i = 0; i < STEP; ++i, dst += ROW) {
                noc_async_read(s.get_noc_addr(l * TOKENS + t + i), dst, ROW);
            }
        }
        noc_async_read_barrier();
        cb_push_back(0, LAYERS * TILES);
    }
}

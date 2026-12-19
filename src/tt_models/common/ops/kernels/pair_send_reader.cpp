// Pair reduce sender: reads the pages, one packet per adder in turn.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t N = get_compile_time_arg_val(0);  // pages per adder
constexpr uint32_t PACKET_TILES = get_compile_time_arg_val(1);
constexpr uint32_t PACKETS = get_compile_time_arg_val(2);
constexpr uint32_t ADDERS = get_compile_time_arg_val(3);
constexpr auto x_args = TensorAccessorArgs<5>();
constexpr uint32_t TB = get_compile_time_arg_val(4);

void kernel_main() {
    const auto s_x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), TB);
    const uint32_t first = get_arg_val<uint32_t>(1);
    // a whole turn of the adders is in flight at a time, so the reads do not wait for each other
    for (uint32_t j = 0; j < PACKETS; ++j) {
        cb_reserve_back(0, ADDERS * PACKET_TILES);
        uint32_t dst = get_write_ptr(0);
        for (uint32_t a = 0; a < ADDERS; ++a) {
            for (uint32_t t = 0; t < PACKET_TILES; ++t, dst += TB) {
                const uint32_t page = j * PACKET_TILES + t;
                if (page < N) {
                    noc_async_read(s_x.get_noc_addr(first + a * N + page), dst, TB);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(0, ADDERS * PACKET_TILES);
    }
}

// Pair reduce adder: reads the local pages and hands over the pages that arrive from the other chip.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t N = get_compile_time_arg_val(0);
constexpr uint32_t PACKET_TILES = get_compile_time_arg_val(1);
constexpr uint32_t PACKETS = get_compile_time_arg_val(2);
constexpr auto x_args = TensorAccessorArgs<5>();
constexpr uint32_t TB = get_compile_time_arg_val(4);

void kernel_main() {
    const auto s_x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), TB);
    const uint32_t first = get_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(2));
    for (uint32_t j = 0; j < PACKETS; ++j) {
        const uint32_t left = N - j * PACKET_TILES;
        const uint32_t tiles = left < PACKET_TILES ? left : PACKET_TILES;
        cb_reserve_back(1, PACKET_TILES);
        const uint32_t dst = get_write_ptr(1);
        for (uint32_t t = 0; t < tiles; ++t) {
            noc_async_read(s_x.get_noc_addr(first + j * PACKET_TILES + t), dst + t * TB, TB);
        }
        noc_async_read_barrier();
        noc_semaphore_wait_min(count, j + 1);
        cb_push_back(1, PACKET_TILES);
        cb_push_back(2, PACKET_TILES);  // the buffer holds everything that arrives
    }
    noc_semaphore_set(count, 0);
}

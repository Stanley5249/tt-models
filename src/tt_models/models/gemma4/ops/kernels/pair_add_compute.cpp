// Pair reduce adder: local + received, tile by tile.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(1, 2, 16);
    add_init(1, 2);
    for (uint32_t i = 0; i < n; ++i) {
        cb_wait_front(1, 1);
        cb_wait_front(2, 1);
        tile_regs_acquire();
        add_tiles(1, 2, 0, 0, 0);
        tile_regs_commit();
        cb_pop_front(1, 1);
        cb_pop_front(2, 1);
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}

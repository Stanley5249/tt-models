// Sum over layers: elementwise, so the row-major data is added as if it were tiles.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_hw_startup.h"

constexpr uint32_t LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t TILES = get_compile_time_arg_val(1);
constexpr uint32_t PAIRED = (LAYERS + 1) & ~1u;  // the reader pads an odd count with zeros

void kernel_main() {
    const uint32_t steps = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 0, 16);
    add_init(0, 0, true);
    for (uint32_t i = 0; i < steps; ++i) {
        cb_wait_front(0, PAIRED * TILES);
        cb_reserve_back(16, TILES);
        for (uint32_t t = 0; t < TILES; ++t) {
            tile_regs_acquire();
            for (uint32_t l = 0; l < PAIRED; l += 2) {
                add_tiles(0, 0, l * TILES + t, (l + 1) * TILES + t, 0);  // accumulates in dest
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 16);
            tile_regs_release();
        }
        cb_push_back(16, TILES);
        cb_pop_front(0, PAIRED * TILES);
    }
}

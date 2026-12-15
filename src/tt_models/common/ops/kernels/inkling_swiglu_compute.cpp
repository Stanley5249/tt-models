// Keep both softcaps, the raw sigmoid and the product in FP32 DEST.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "inkling_swiglu.hpp"

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 1, 16);
    for (uint32_t i = 0; i < n; i += 2) {
        const uint32_t count = i + 1 < n ? 2 : 1;
        cb_wait_front(0, count);
        cb_wait_front(1, count);
        tile_regs_acquire();
        copy_init(0);
        for (uint32_t t = 0; t < count; ++t) {
            copy_tile(0, t, t);
            copy_tile(1, t, 2 + t);
            copy_tile(0, t, 4 + t);
        }
        inkling_activate<1, 2, 4>(count);
        tile_regs_commit();
        cb_reserve_back(16, count);
        tile_regs_wait();
        for (uint32_t t = 0; t < count; ++t) {
            pack_tile(t, 16);
        }
        tile_regs_release();
        cb_push_back(16, count);
        cb_pop_front(0, count);
        cb_pop_front(1, count);
    }
}

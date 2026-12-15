// Keep both softcaps, the raw sigmoid and the product in FP32 DEST.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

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
        binop_with_scalar_tile_init();
        for (uint32_t t = 0; t < count; ++t) {
            mul_unary_tile(t, 0x3e800000);      // 1 / 4
            mul_unary_tile(2 + t, 0x3d23d70a);  // 1 / 25
        }
        tanh_tile_init();
        for (uint32_t t = 0; t < count; ++t) {
            tanh_tile(t);
            tanh_tile(2 + t);
        }
        binop_with_scalar_tile_init();
        for (uint32_t t = 0; t < count; ++t) {
            mul_unary_tile(t, 0x40800000);      // 4
            mul_unary_tile(2 + t, 0x41c80000);  // 25
        }
        sigmoid_tile_init();
        for (uint32_t t = 0; t < count; ++t) {
            sigmoid_tile(4 + t);
        }
        mul_binary_tile_init();
        for (uint32_t t = 0; t < count; ++t) {
            mul_binary_tile(t, 4 + t, t);
            mul_binary_tile(t, 2 + t, t);
        }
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

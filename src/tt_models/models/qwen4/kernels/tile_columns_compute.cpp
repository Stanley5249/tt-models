#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t TERMS = get_compile_time_arg_val(2);
constexpr uint32_t TILES = get_compile_time_arg_val(3);
#ifndef QWEN_GDN_SILU
constexpr uint32_t SCALE = get_compile_time_arg_val(4);
#endif

void kernel_main() {
    const uint32_t first = get_absolute_logical_y() * get_compile_time_arg_val(0) + get_absolute_logical_x();
    constexpr uint32_t stride = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(0, 1, 16);
    mul_init(0, 1);
#ifdef QWEN_GDN_SILU
    silu_tile_init();
#else
    binop_with_scalar_tile_init();
#endif
    for (uint32_t col = first; col < TILES; col += stride) {
        cb_wait_front(0, TERMS);
        cb_wait_front(1, TERMS);
        cb_reserve_back(16, 1);
        tile_regs_acquire();
        for (uint32_t s = 0; s < TERMS; ++s) {
            mul_tiles(0, 1, s, s, 0);
        }
#ifdef QWEN_GDN_SILU
        silu_tile(0);
#else
        mul_unary_tile(0, SCALE);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_pop_front(0, TERMS);
        cb_pop_front(1, TERMS);
        cb_push_back(16, 1);
    }
}

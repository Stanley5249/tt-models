#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t TILES = get_compile_time_arg_val(2);
constexpr uint32_t TWO = 0x40000000;

void kernel_main() {
    const uint32_t first = get_absolute_logical_y() * get_compile_time_arg_val(0) + get_absolute_logical_x();
    constexpr uint32_t stride = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(0, 1, 16);
    for (uint32_t page = first; page < TILES; page += stride) {
        cb_wait_front(2, 1);
        cb_reserve_back(4, 1);
        copy_init(2);
        tile_regs_acquire();
        copy_tile(2, 0, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, TWO);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 4);
        tile_regs_release();
        cb_pop_front(2, 1);
        cb_push_back(4, 1);

        cb_wait_front(1, 1);
        cb_wait_front(4, 1);
        cb_reserve_back(5, 1);
        mul_bcast_cols_init(1, 4);
        tile_regs_acquire();
        mul_tiles_bcast_cols(1, 4, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 5);
        tile_regs_release();
        cb_pop_front(1, 1);
        cb_pop_front(4, 1);
        cb_push_back(5, 1);

        cb_wait_front(0, 1);
        cb_wait_front(5, 1);
        cb_reserve_back(16, 1);
        add_init(0, 5);
        tile_regs_acquire();
        add_tiles(0, 5, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_pop_front(0, 1);
        cb_pop_front(5, 1);
        cb_push_back(16, 1);
    }
}

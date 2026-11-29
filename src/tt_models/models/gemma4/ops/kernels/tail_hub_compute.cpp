// Hub compute of the norm rounds: inv = 1 / sqrt(sum / width + eps) from the workers' sums of squares.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "tail.hpp"

constexpr uint32_t WORKERS = get_compile_time_arg_val(0);

void kernel_main() {
    const uint32_t eps_bits = get_arg_val<uint32_t>(0);
    const uint32_t inv_w_bits = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(CB_SQIN, CB_SQIN, CB_SUM);
    for (uint32_t r = 0; r < ROUNDS; ++r) {
        cb_wait_front(CB_SQIN, WORKERS);
        reconfig_full_operand(CB_SQIN, CB_SQIN);
        pack_reconfig_data_format(CB_SUM);
        add_init(CB_SQIN, CB_SQIN, true);
        cb_reserve_back(CB_SUM, 1);
        tile_regs_acquire();
        for (uint32_t w = 0; w + 1 < WORKERS; w += 2) {
            add_tiles(CB_SQIN, CB_SQIN, w, w + 1, 0);  // accumulates in dest
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_SUM);
        tile_regs_release();
        cb_push_back(CB_SUM, 1);
        cb_pop_front(CB_SQIN, WORKERS);

        cb_wait_front(CB_SUM, 1);
        cb_wait_front(CB_ONES, 1);
        // the row sums land in column 0
        reconfig_full_operand(CB_ONES, CB_SUM);
        pack_reconfig_data_format(CB_INVOUT);
        matmul_block_init(CB_SUM, CB_ONES, 0, 1, 1, 1);
        tile_regs_acquire();
        matmul_block(CB_SUM, CB_ONES, 0, 0, 0, 0, 1, 1, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_w_bits);
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile<RsqrtMode::Default>(0);
        tile_regs_commit();
        cb_reserve_back(CB_INVOUT, 1);
        tile_regs_wait();
        pack_tile(0, CB_INVOUT);
        tile_regs_release();
        cb_push_back(CB_INVOUT, 1);
        cb_pop_front(CB_SUM, 1);
    }
}

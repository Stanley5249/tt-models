// Reducer compute of the hyper-connection mix (see hyper.hpp).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "matmul_fidelity.hpp"
#include "hyper.hpp"

static_assert(W % 2 == 0, "workers are summed in pairs");
static_assert(2 * S <= 8, "sums and products fit in dest");

void kernel_main() {
    const uint32_t c = get_arg_val<uint32_t>(0);
    const uint32_t eps_bits = get_arg_val<uint32_t>(1);
    const uint32_t inv_h_bits = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup(CB_RIN, CB_RIN, CB_RSUM);

    // totals over the workers: sums of squares in dest 0..S-1, products in dest S..2S-1
    cb_wait_front(CB_RIN, W * RIN_T);
    reconfig_full_operand(CB_RIN, CB_RIN);
    add_init(CB_RIN, CB_RIN, true);
    tile_regs_acquire();
    for (uint32_t t = 0; t < RIN_T; ++t) {
        for (uint32_t q = 0; q < W; q += 2) {
            add_tiles(CB_RIN, CB_RIN, q * RIN_T + t, (q + 1) * RIN_T + t, t);  // accumulates in dest
        }
    }
    tile_regs_commit();
    cb_reserve_back(CB_RSUM, S);
    cb_reserve_back(CB_RU, S);
    tile_regs_wait();
    pack_reconfig_data_format(CB_RSUM);
    for (uint32_t s = 0; s < S; ++s) {
        pack_tile(s, CB_RSUM);
    }
    pack_reconfig_data_format(CB_RU);
    for (uint32_t s = 0; s < S; ++s) {
        pack_tile(S + s, CB_RU);
    }
    tile_regs_release();
    cb_push_back(CB_RSUM, S);
    cb_push_back(CB_RU, S);
    cb_pop_front(CB_RIN, W * RIN_T);

    // inv_s = rsqrt(row sum / H + eps), in column 0
    cb_wait_front(CB_CONST, S + 1);
    cb_wait_front(CB_RSUM, S);
    reconfig_full_operand(CB_CONST, CB_RSUM);
    matmul_block_init_fid<MathFidelity::HiFi4>(CB_RSUM, CB_CONST, 0, 1, 1, 1);
    tile_regs_acquire();
    for (uint32_t s = 0; s < S; ++s) {
        matmul_block_fid<MathFidelity::HiFi4>(CB_RSUM, CB_CONST, s, 0, s, 1, 1, 1);
    }
    binop_with_scalar_tile_init();
    for (uint32_t s = 0; s < S; ++s) {
        mul_unary_tile(s, inv_h_bits);
        add_unary_tile(s, eps_bits);
    }
    rsqrt_tile_init();
    for (uint32_t s = 0; s < S; ++s) {
        rsqrt_tile<RsqrtMode::Default>(s);
    }
    tile_regs_commit();
    cb_reserve_back(CB_RINV, S);
    tile_regs_wait();
    pack_reconfig_data_format(CB_RINV);
    for (uint32_t s = 0; s < S; ++s) {
        pack_tile(s, CB_RINV);
    }
    tile_regs_release();
    cb_push_back(CB_RINV, S);
    cb_pop_front(CB_RSUM, S);

    // r = sum_s u_s * inv_s
    cb_wait_front(CB_RU, S);
    cb_wait_front(CB_RINV, S);
    reconfig_full_operand(CB_RU, CB_RINV);
    mul_bcast_cols_init(CB_RU, CB_RINV);
    tile_regs_acquire();
    for (uint32_t s = 0; s < S; ++s) {
        mul_tiles_bcast_cols(CB_RU, CB_RINV, s, s, s);
    }
    add_binary_tile_init();
    for (uint32_t s = 1; s < S; ++s) {
        add_binary_tile(0, s, 0);
    }
    if (c < LOW_T) {
        silu_tile_init();
        silu_tile(0);
        tile_regs_commit();
        cb_reserve_back(CB_ROUT, 1);
        tile_regs_wait();
        pack_reconfig_data_format(CB_ROUT);
        pack_tile(0, CB_ROUT);
        tile_regs_release();
        cb_push_back(CB_ROUT, 1);
    } else {
        sigmoid_tile_init();
        sigmoid_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x40000000u);  // 2.0f
        tile_regs_commit();
        cb_reserve_back(CB_RTMP, 1);
        tile_regs_wait();
        pack_reconfig_data_format(CB_RTMP);
        pack_tile(0, CB_RTMP);
        tile_regs_release();
        cb_push_back(CB_RTMP, 1);
        // one tile per stream with its weight in column 0
        cb_wait_front(CB_RTMP, 1);
        reconfig_full_operand(CB_CONST, CB_RTMP);
        matmul_block_init_fid<MathFidelity::HiFi4>(CB_RTMP, CB_CONST, 0, 1, 1, 1);
        tile_regs_acquire();
        for (uint32_t s = 0; s < S; ++s) {
            matmul_block_fid<MathFidelity::HiFi4>(CB_RTMP, CB_CONST, 0, 1 + s, s, 1, 1, 1);
        }
        tile_regs_commit();
        cb_reserve_back(CB_ROUT, S);
        tile_regs_wait();
        pack_reconfig_data_format(CB_ROUT);
        for (uint32_t s = 0; s < S; ++s) {
            pack_tile(s, CB_ROUT);
        }
        tile_regs_release();
        cb_push_back(CB_ROUT, S);
        cb_pop_front(CB_RTMP, 1);
    }
    cb_pop_front(CB_RU, S);
    cb_pop_front(CB_RINV, S);
}

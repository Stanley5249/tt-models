// Reducer compute of the hyper-connection mix (see hyper.hpp).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "../../../../common/ops/kernels/matmul_fidelity.hpp"
#include "hyper.hpp"
#include "sfpu_rows.hpp"

constexpr MathFidelity FID = MathFidelity::HiFi3;

// Splits the total in CB_RTOT into S tiles with column s in column 0, packed to `out`.
FORCE_INLINE void split_streams(uint32_t out) {
    cb_wait_front(CB_RTOT, 1);
    cb_wait_front(CB_CONST, S);
    reconfig_full_operand(CB_CONST, CB_RTOT);
    matmul_block_init_fid<FID>(CB_RTOT, CB_CONST, 0, 1, 1, 1);
    tile_regs_acquire();
    for (uint32_t s = 0; s < S; ++s) {
        matmul_block_fid<FID>(CB_RTOT, CB_CONST, 0, s, s, 1, 1, 1);
    }
    tile_regs_commit();
    cb_reserve_back(out, S);
    tile_regs_wait();
    pack_reconfig_data_format(out);
    for (uint32_t s = 0; s < S; ++s) {
        pack_tile(s, out);
    }
    tile_regs_release();
    cb_push_back(out, S);
    cb_pop_front(CB_RTOT, 1);
}

// Sums the stacked tiles of every token into dest `idst`: selector k times stacked tile k.
FORCE_INLINE void stacked_sum(uint32_t cb, uint32_t first, uint32_t idst) {
    for (uint32_t k = 0; k < STACK_T; ++k) {
        matmul_block_fid<FID>(CB_RSEL, cb, k, first + k, idst, 1, 1, STACK_T);
    }
}

void kernel_main() {
    const uint32_t eps_bits = get_arg_val<uint32_t>(0);
    const uint32_t inv_h_bits = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(CB_RSEL, CB_RIN, CB_RTOT);
    cb_wait_front(CB_RSEL, STACK_T);

    // inv_s = rsqrt(sum_s / H + eps) in column s, then one tile per stream
    cb_wait_front(CB_RIN, STACK_T);
    reconfig_full_operand(CB_RIN, CB_RSEL);
    matmul_block_init_fid<FID>(CB_RSEL, CB_RIN, 0, 1, 1, STACK_T);
    tile_regs_acquire();
    stacked_sum(CB_RIN, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_h_bits, rows_mode<TILE_H>());
    add_unary_tile(0, eps_bits, rows_mode<TILE_H>());
    rsqrt_tile_init();
    rsqrt_rows<TILE_H>(0);
    tile_regs_commit();
    cb_reserve_back(CB_RTOT, 1);
    tile_regs_wait();
    pack_reconfig_data_format(CB_RTOT);
    pack_tile(0, CB_RTOT);
    tile_regs_release();
    cb_push_back(CB_RTOT, 1);
    cb_pop_front(CB_RIN, STACK_T);
    split_streams(CB_RINV);

    // low = silu(u[:LOW_T]); with COMBINE, w = 2 sigmoid(u[LOW_T])
    cb_wait_front(CB_RU, WD_COLS * STACK_T);
    reconfig_full_operand(CB_RU, CB_RSEL);
    matmul_block_init_fid<FID>(CB_RSEL, CB_RU, 0, 1, 1, STACK_T);
    tile_regs_acquire();
    for (uint32_t c = 0; c < LOW_T; ++c) {
        stacked_sum(CB_RU, c * STACK_T, c);
    }
    silu_tile_init();
    for (uint32_t c = 0; c < LOW_T; ++c) {
        silu_rows<TILE_H>(c);
    }
    tile_regs_commit();
    cb_reserve_back(CB_RLOW, LOW_T);
    tile_regs_wait();
    pack_reconfig_data_format(CB_RLOW);
    for (uint32_t c = 0; c < LOW_T; ++c) {
        pack_tile(c, CB_RLOW);
    }
    tile_regs_release();
    cb_push_back(CB_RLOW, LOW_T);
    if constexpr (COMBINE) {
        reconfig_full_operand(CB_RU, CB_RSEL);
        matmul_block_init_fid<FID>(CB_RSEL, CB_RU, 0, 1, 1, STACK_T);
        tile_regs_acquire();
        stacked_sum(CB_RU, LOW_T * STACK_T, 0);
        sigmoid_tile_init();
        sigmoid_rows<TILE_H>(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x40000000u, rows_mode<TILE_H>());  // 2.0f
        tile_regs_commit();
        cb_reserve_back(CB_RTOT, 1);
        tile_regs_wait();
        pack_reconfig_data_format(CB_RTOT);
        pack_tile(0, CB_RTOT);
        tile_regs_release();
        cb_push_back(CB_RTOT, 1);
        split_streams(CB_RW);
    }
    cb_pop_front(CB_RU, WD_COLS * STACK_T);
}

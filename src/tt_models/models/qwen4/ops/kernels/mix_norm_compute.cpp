// mix_norm compute, per unit (s, r):
//   with INJECT, x2 = x + y * w_s (packed to CB_X2 and CB_X2OUT), else x2 = x (read into CB_X2);
//   inv = rsqrt(mean(x2^2) + eps) per row; xn = x2 * gamma_s / S * inv.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "../../../../common/ops/kernels/matmul_fidelity.hpp"
#include "mix_prefill.hpp"

constexpr bool INJECT = get_compile_time_arg_val(0);
constexpr uint32_t H_T = get_compile_time_arg_val(1);
constexpr uint32_t CH = get_compile_time_arg_val(3);

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t eps_bits = get_arg_val<uint32_t>(1);
    const uint32_t inv_h_bits = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup(CB_X2, CB_X2, CB_SQ);
    cb_wait_front(CB_SEL, 1);
    for (uint32_t u = 0; u < count; ++u) {
        if constexpr (INJECT) {
            cb_wait_front(CB_W, 1);
            cb_reserve_back(CB_X2, H_T);
            for (uint32_t j = 0; j < H_T; j += CH) {
                cb_wait_front(CB_Y, CH);
                cb_wait_front(CB_X, CH);
                tile_regs_acquire();
                reconfig_full_operand(CB_Y, CB_W);
                mul_bcast_cols_init(CB_Y, CB_W);
                for (uint32_t i = 0; i < CH; ++i) {
                    mul_tiles_bcast_cols(CB_Y, CB_W, i, 0, i);
                }
                reconfig_full_operand_srca(CB_X);
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_X);
                for (uint32_t i = 0; i < CH; ++i) {
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_X, i, i);
                }
                tile_regs_commit();
                cb_reserve_back(CB_X2OUT, CH);
                tile_regs_wait();
                pack_reconfig_data_format(CB_X2);
                for (uint32_t i = 0; i < CH; ++i) {
                    pack_tile(i, CB_X2);
                }
                for (uint32_t i = 0; i < CH; ++i) {
                    pack_tile(i, CB_X2OUT);
                }
                tile_regs_release();
                cb_push_back(CB_X2OUT, CH);
                cb_pop_front(CB_X, CH);
                cb_pop_front(CB_Y, CH);
            }
            cb_push_back(CB_X2, H_T);
            cb_pop_front(CB_W, 1);
        }

        // the squares summed over the tiles, then over the columns by a matmul with the selector
        cb_wait_front(CB_X2, H_T);
        reconfig_full_operand(CB_X2, CB_X2);
        mul_init(CB_X2, CB_X2);
        tile_regs_acquire();
        for (uint32_t j = 0; j < H_T; ++j) {
            mul_tiles(CB_X2, CB_X2, j, j, 0);  // accumulates in dest
        }
        tile_regs_commit();
        cb_reserve_back(CB_SQ, 1);
        tile_regs_wait();
        pack_reconfig_data_format(CB_SQ);
        pack_tile(0, CB_SQ);
        tile_regs_release();
        cb_push_back(CB_SQ, 1);

        cb_wait_front(CB_SQ, 1);
        reconfig_full_operand(CB_SEL, CB_SQ);
        matmul_block_init_fid<MathFidelity::HiFi3>(CB_SQ, CB_SEL, 0, 1, 1, 1);
        tile_regs_acquire();
        matmul_block_fid<MathFidelity::HiFi3>(CB_SQ, CB_SEL, 0, 0, 0, 1, 1, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_h_bits);
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        cb_reserve_back(CB_INV, 1);
        tile_regs_wait();
        pack_reconfig_data_format(CB_INV);
        pack_tile(0, CB_INV);
        tile_regs_release();
        cb_push_back(CB_INV, 1);
        cb_pop_front(CB_SQ, 1);

        // xn = x2 * gamma / S (row 0 of a gamma tile, broadcast) to fp32 CB_T, then times inv
        cb_wait_front(CB_INV, 1);
        for (uint32_t j = 0; j < H_T; j += CH) {
            cb_wait_front(CB_G, CH);
            tile_regs_acquire();
            reconfig_full_operand(CB_X2, CB_G);
            mul_bcast_rows_init(CB_X2, CB_G);
            for (uint32_t i = 0; i < CH; ++i) {
                mul_tiles_bcast_rows(CB_X2, CB_G, j + i, i, i);
            }
            tile_regs_commit();
            cb_reserve_back(CB_T, CH);
            tile_regs_wait();
            pack_reconfig_data_format(CB_T);
            for (uint32_t i = 0; i < CH; ++i) {
                pack_tile(i, CB_T);
            }
            tile_regs_release();
            cb_push_back(CB_T, CH);
            cb_pop_front(CB_G, CH);

            cb_wait_front(CB_T, CH);
            tile_regs_acquire();
            reconfig_full_operand(CB_T, CB_INV);
            mul_bcast_cols_init(CB_T, CB_INV);
            for (uint32_t i = 0; i < CH; ++i) {
                mul_tiles_bcast_cols(CB_T, CB_INV, i, 0, i);
            }
            tile_regs_commit();
            cb_reserve_back(CB_XN, CH);
            tile_regs_wait();
            pack_reconfig_data_format(CB_XN);
            for (uint32_t i = 0; i < CH; ++i) {
                pack_tile(i, CB_XN);
            }
            tile_regs_release();
            cb_push_back(CB_XN, CH);
            cb_pop_front(CB_T, CH);
        }
        cb_pop_front(CB_INV, 1);
        cb_pop_front(CB_X2, H_T);
    }
}

// Compacted experts, compute: out = (w * gelu_tanh(x @ gate) * (x @ up)) @ down for the rows of a job.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "matmul_fidelity.hpp"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "routed_common.hpp"
#ifdef INKLING_SWIGLU
#include "inkling_swiglu.hpp"
#endif

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_GU, CB_H);
    while (true) {
        cb_wait_front(CB_CTL, 1);
        const uint32_t rows = read_tile_value(CB_CTL, 0, 0);
        const uint32_t expert = read_tile_value(CB_CTL, 0, 1);
        cb_pop_front(CB_CTL, 1);
        if (rows == 0) {
            break;
        }
        cb_reserve_back(CB_X, 2 * H_T);
        reconfig_data_format_srca(CB_XRM);
        pack_reconfig_data_format(CB_X);
        tilize_init(CB_XRM, H_T, CB_X);
        for (uint32_t r = 0; r < rows; ++r) {
            cb_wait_front(CB_XRM, H_T);
            tilize_block(CB_XRM, H_T, CB_X, 0, r * H_T);
            cb_pop_front(CB_XRM, H_T);
        }
        tilize_uninit(CB_XRM, CB_X);
        cb_push_back(CB_X, 2 * H_T);

        cb_wait_front(CB_X, 2 * H_T);
        cb_wait_front(CB_RW, 2);
        cb_reserve_back(CB_H, 2 * I_T);
        pack_reconfig_data_format(CB_H);
        for (uint32_t c = 0; c < I_T; ++c) {
            cb_wait_front(CB_GU, GU_T);
            reconfig_data_format(CB_GU, CB_X);
            matmul_block_init_fid<MM_FIDELITY>(CB_X, CB_GU, 0, 2, rows, H_T);
            tile_regs_acquire();
            for (uint32_t i = 0; i < H_T; ++i) {
                matmul_block_fid<MM_FIDELITY>(CB_X, CB_GU, i, 2 * i, 0, 2, rows, H_T);
            }
            reconfig_data_format_srca(CB_GU, CB_RW);
            copy_init(CB_RW);
            for (uint32_t r = 0; r < rows; ++r) {
                copy_tile(CB_RW, r, 2 * rows + r);
            }
#ifdef INKLING_SWIGLU
            // Up to two tile rows: 0..3 hold gate/up, 4..5 the routing
            // weights, and 6..7 copies of the raw gates for sigmoid.
            inkling_copy_init();
            for (uint32_t r = 0; r < rows; ++r) {
                inkling_copy_gate(2 * r, 6 + r);
            }
            inkling_activate<2, 1, 6>(rows);
#elif defined(USE_SILU)
            silu_tile_init();
            for (uint32_t r = 0; r < rows; ++r) {
                silu_tile(2 * r);
            }
#else
            gelu_tanh_tile_init<false>();
            for (uint32_t r = 0; r < rows; ++r) {
                gelu_tanh_tile<false>(2 * r);
            }
#endif
            mul_binary_tile_init();
            for (uint32_t r = 0; r < rows; ++r) {
#ifndef INKLING_SWIGLU
                mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
#endif
                mul_binary_tile(2 * r, 2 * rows + r, 2 * r);
            }
            tile_regs_commit();
            cb_pop_front(CB_GU, GU_T);
            tile_regs_wait();
            for (uint32_t r = 0; r < rows; ++r) {
                pack_tile<true>(2 * r, CB_H, r * I_T + (first_unit(expert) + c) % I_T);
            }
            tile_regs_release();
        }
        cb_push_back(CB_H, 2 * I_T);
        cb_pop_front(CB_X, 2 * H_T);
        cb_pop_front(CB_RW, 2);
        cb_wait_front(CB_H, 2 * I_T);
        cb_reserve_back(CB_OUT, 2 * H_T);
        for (uint32_t q = 0; q < BLOCKS; ++q) {
            cb_wait_front(CB_D, D_T);
            if (q == 0) {
                reconfig_data_format(CB_D, CB_H);
                matmul_block_init_fid<MM_FIDELITY>(CB_H, CB_D, 0, DC, rows, I_T);
                pack_untilize_dest_init<DC, H_T>(CB_OUT);
            }
            tile_regs_acquire();
            for (uint32_t i = 0; i < I_T; ++i) {
                matmul_block_fid<MM_FIDELITY>(CB_H, CB_D, i, DC * i, 0, DC, rows, I_T);
            }
            tile_regs_commit();
            cb_pop_front(CB_D, D_T);
            tile_regs_wait();
            pack_untilize_dest<DC, H_T>(CB_OUT, rows, (first_block(expert) + q) % BLOCKS);
            tile_regs_release();
        }
        pack_untilize_uninit(CB_OUT);
        cb_push_back(CB_OUT, 2 * H_T);
        cb_pop_front(CB_H, 2 * I_T);
    }
}

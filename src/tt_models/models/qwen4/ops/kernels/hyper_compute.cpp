// Worker compute of the hyper-connection mix (see hyper.hpp).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "matmul_fidelity.hpp"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "hyper.hpp"
#include "sfpu_rows.hpp"

constexpr MathFidelity FID = MathFidelity::HiFi2;

void kernel_main() {
    constexpr uint32_t XCB = INJECT ? CB_XN : CB_X;
    compute_kernel_hw_startup(CB_X, CB_X, CB_SQ);
    cb_wait_front(CB_X, K_T);

    // 0. x += y * w_s
    if constexpr (INJECT) {
        cb_wait_front(CB_Y, NCOL);
        cb_wait_front(CB_WI, S);
        reconfig_full_operand(CB_Y, CB_WI);
        pack_reconfig_data_format(CB_XN);
        cb_reserve_back(CB_XN, K_T);
        tile_regs_acquire();
        mul_bcast_cols_init(CB_Y, CB_WI);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t j = 0; j < NCOL; ++j) {
                mul_tiles_bcast_cols(CB_Y, CB_WI, j, s, s * NCOL + j);
            }
        }
        reconfig_full_operand_srca(CB_X);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_X);
        for (uint32_t i = 0; i < K_T; ++i) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_X, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < K_T; ++i) {
            pack_tile(i, CB_XN);
        }
        tile_regs_release();
        cb_push_back(CB_XN, K_T);
        cb_pop_front(CB_Y, NCOL);
        cb_pop_front(CB_WI, S);
        cb_wait_front(CB_XN, K_T);
    }

    // 1. per stream, the sum of squares: elementwise, then the row sums in column s
    reconfig_full_operand(XCB, XCB);
    pack_reconfig_data_format(CB_SQ);
    mul_init(XCB, XCB);
    cb_reserve_back(CB_SQ, S);
    tile_regs_acquire();
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t j = 0; j < NCOL; ++j) {
            mul_tiles(XCB, XCB, s * NCOL + j, s * NCOL + j, s);  // accumulates in dest
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t s = 0; s < S; ++s) {
        pack_tile(s, CB_SQ);
    }
    tile_regs_release();
    cb_push_back(CB_SQ, S);
    cb_wait_front(CB_SQ, S);
    cb_wait_front(CB_SEL, S);
    reconfig_full_operand(CB_SEL, CB_SQ);
    matmul_block_init_fid<MathFidelity::HiFi3>(CB_SQ, CB_SEL, 0, 1, 1, 1);
    cb_reserve_back(CB_SUM, 1);
    tile_regs_acquire();
    for (uint32_t s = 0; s < S; ++s) {
        matmul_block_fid<MathFidelity::HiFi3>(CB_SQ, CB_SEL, s, s, 0, 1, 1, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_SUM);
    tile_regs_release();
    cb_push_back(CB_SUM, 1);
    cb_pop_front(CB_SQ, S);
    cb_pop_front(CB_SEL, S);

    // 2. xs = x * inv_s * gamma / S, once the inverse norms arrived
    cb_wait_front(CB_INV, S);
    cb_wait_front(CB_G, K_T);
    reconfig_full_operand(XCB, CB_INV);
    pack_reconfig_data_format(CB_XS);
    cb_reserve_back(CB_XS, K_T);
    tile_regs_acquire();
    mul_bcast_cols_init(XCB, CB_INV);
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t j = 0; j < NCOL; ++j) {
            mul_tiles_bcast_cols(XCB, CB_INV, s * NCOL + j, s, s * NCOL + j);
        }
    }
    reconfig_full_operand_srca(CB_G);
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_G);
    for (uint32_t i = 0; i < K_T; ++i) {
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_G, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < K_T; ++i) {
        pack_tile(i, CB_XS);
    }
    tile_regs_release();
    cb_push_back(CB_XS, K_T);
    cb_pop_front(CB_INV, S);
    cb_pop_front(CB_G, K_T);
    cb_pop_front(XCB, K_T);
    if constexpr (INJECT) {
        cb_pop_front(CB_X, K_T);
    }

    //    u[c] = xs @ Wd[:, c], in two dest passes
    cb_wait_front(CB_XS, K_T);
    pack_reconfig_data_format(CB_U);
    cb_reserve_back(CB_U, WD_COLS);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t width = pass == 0 ? PASS0 : PASS1;
        const uint32_t base = pass == 0 ? 0 : K_T * PASS0;
        cb_wait_front(CB_W, base + K_T * width);
        reconfig_full_operand(CB_W, CB_XS);  // matmul: srcA = in1, srcB = in0
        matmul_block_init_fid<FID>(CB_XS, CB_W, 0, width, 1, K_T);
        tile_regs_acquire();
        for (uint32_t k = 0; k < K_T; ++k) {
            matmul_block_fid<FID>(CB_XS, CB_W, k, base + k * width, 0, width, 1, K_T);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < width; ++c) {
            pack_tile(c, CB_U);
        }
        tile_regs_release();
    }
    cb_push_back(CB_U, WD_COLS);

    // 3. mixed_j = sum_s sigmoid(low @ Wu[:, (s, j)]) * xs_s,j
    cb_wait_front(CB_LOW, LOW_T);
    cb_wait_front(CB_W, WD_T + WU_T);
    reconfig_full_operand(CB_W, CB_LOW);
    pack_reconfig_data_format(CB_MIX);
    matmul_block_init_fid<FID>(CB_LOW, CB_W, 0, K_T, 1, LOW_T);
    tile_regs_acquire();
    for (uint32_t k = 0; k < LOW_T; ++k) {
        matmul_block_fid<FID>(CB_LOW, CB_W, k, WD_T + k * K_T, 0, K_T, 1, LOW_T);
    }
    sigmoid_tile_init();
    for (uint32_t i = 0; i < K_T; ++i) {
        sigmoid_rows<TILE_H>(i);
    }
    reconfig_full_operand_srca(CB_XS);
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_XS);
    for (uint32_t i = 0; i < K_T; ++i) {
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_XS, i, i);
    }
    add_binary_tile_init();
    for (uint32_t s = 1; s < S; ++s) {
        for (uint32_t j = 0; j < NCOL; ++j) {
            add_binary_tile(j, s * NCOL + j, j, rows_mode<TILE_H>());
        }
    }
    tile_regs_commit();
    cb_reserve_back(CB_MIX, NCOL);
    tile_regs_wait();
    for (uint32_t j = 0; j < NCOL; ++j) {
        pack_tile(j, CB_MIX);
    }
    tile_regs_release();
    cb_push_back(CB_MIX, NCOL);
    cb_pop_front(CB_LOW, LOW_T);
    cb_pop_front(CB_W, WD_T + WU_T);
    cb_pop_front(CB_XS, K_T);
}

// Worker compute of the hyper-connection mix (see hyper.hpp).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "../../../../common/ops/kernels/matmul_fidelity.hpp"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "hyper.hpp"
#include "sfpu_rows.hpp"

constexpr MathFidelity FID = MathFidelity::HiFi2;

void kernel_main() {
#ifdef PREFETCHED  // this call's slots start at this tile of the ring
    UNPACK((get_local_cb_interface(W_CB).fifo_rd_ptr +=
            get_arg_val<uint32_t>(0) * get_local_cb_interface(W_CB).fifo_page_size));
#endif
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

    //    u[c] = xs @ Wd[:, c]: the LOW_T columns in one dest pass, then the injection column
    cb_wait_front(CB_XS, K_T);
    pack_reconfig_data_format(CB_U);
    cb_reserve_back(CB_U, WD_COLS);
    reconfig_full_operand(W_CB, CB_XS);  // matmul: srcA = in1, srcB = in0
    matmul_block_init_fid<FID>(CB_XS, W_CB, 0, LOW_T, 1, K_T);
    tile_regs_acquire();
    for (uint32_t k = 0; k < K_T; ++k) {
        if (k % ROWS == 0) {
            cb_wait_front(W_CB, SLOT);
        }
        matmul_block_fid<FID>(CB_XS, W_CB, k, k % ROWS * LOW_T, 0, LOW_T, 1, K_T);
        if (k % ROWS == ROWS - 1 && k + 1 < K_T) {
            cb_pop_front(W_CB, SLOT);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < LOW_T; ++c) {
        pack_tile(c, CB_U);
    }
    tile_regs_release();
    if constexpr (COMBINE) {
        matmul_block_init_fid<FID>(CB_XS, W_CB, 0, 1, 1, K_T);
        tile_regs_acquire();
        for (uint32_t k = 0; k < K_T; ++k) {
            matmul_block_fid<FID>(CB_XS, W_CB, k, INJECT_AT + k, 0, 1, 1, K_T);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_U);
        tile_regs_release();
    }
    cb_pop_front(W_CB, SLOT);
    cb_push_back(CB_U, WD_COLS);

    // 3. mixed_j = sum_s sigmoid(low @ Wu[:, (s, j)]) * xs_s,j
    cb_wait_front(CB_LOW, LOW_T);
    reconfig_full_operand(W_CB, CB_LOW);
    pack_reconfig_data_format(CB_MIX);
    matmul_block_init_fid<FID>(CB_LOW, W_CB, 0, K_T, 1, LOW_T);
    tile_regs_acquire();
    for (uint32_t l = 0; l < LOW_T; ++l) {
        if (l % ROWS == 0) {
            cb_wait_front(W_CB, SLOT);
        }
        matmul_block_fid<FID>(CB_LOW, W_CB, l, l % ROWS * K_T, 0, K_T, 1, LOW_T);
        if (l % ROWS == ROWS - 1 || l + 1 == LOW_T) {
            cb_pop_front(W_CB, SLOT);
        }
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
    cb_pop_front(CB_XS, K_T);
}

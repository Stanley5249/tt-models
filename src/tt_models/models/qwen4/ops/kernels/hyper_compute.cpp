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

// Two streams per dest window: WC column tiles of Wd each.
constexpr uint32_t WC = WD_COLS % 3 == 0 ? 3 : 4;
constexpr uint32_t GROUPS = WD_COLS / WC;
constexpr uint32_t SPW = 8 / (2 * WC) >= 1 ? 2 : 1;  // streams per window
static_assert(WD_COLS % WC == 0, "Wd columns must split into windows");
static_assert(SPW * WC <= 8, "a window must fit in dest");
static_assert(K_T <= 8, "one worker holds at most 8 tiles");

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

    // 1. per stream, the elementwise sum of squares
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

    // 2. u[c, s] = x_s @ Wd[s rows, c]
    cb_wait_front(CB_W, WD_T);
    reconfig_full_operand(CB_W, XCB);  // matmul: srcA = in1, srcB = in0
    pack_reconfig_data_format(CB_U);
    matmul_block_init_fid<MathFidelity::HiFi2>(XCB, CB_W, 0, WC, 1, K_T);
    cb_reserve_back(CB_U, WD_COLS * S);
    for (uint32_t s0 = 0; s0 < S; s0 += SPW) {
        for (uint32_t g = 0; g < GROUPS; ++g) {
            tile_regs_acquire();
            for (uint32_t ds = 0; ds < SPW; ++ds) {
                const uint32_t s = s0 + ds;
                for (uint32_t j = 0; j < NCOL; ++j) {
                    const uint32_t k = s * NCOL + j;
                    matmul_block_fid<MathFidelity::HiFi2>(XCB, CB_W, k, k * WD_COLS + g * WC, ds * WC, WC, 1, K_T);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t ds = 0; ds < SPW; ++ds) {
                for (uint32_t c = 0; c < WC; ++c) {
                    pack_tile<true>(ds * WC + c, CB_U, (g * WC + c) * S + s0 + ds);
                }
            }
            tile_regs_release();
        }
    }
    cb_push_back(CB_U, WD_COLS * S);

    // 3. xs = x * inv_s * gamma / S, once the inverse RMS arrived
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

    // 4. mixed_j = sum_s sigmoid(low @ Wu[:, (s, j)]) * xs_s,j
    cb_wait_front(CB_LOW, LOW_T);
    cb_wait_front(CB_W, WD_T + WU_T);
    cb_wait_front(CB_XS, K_T);
    reconfig_full_operand(CB_W, CB_LOW);
    pack_reconfig_data_format(CB_MIX);
    matmul_block_init_fid<MathFidelity::HiFi2>(CB_LOW, CB_W, 0, K_T, 1, LOW_T);
    tile_regs_acquire();
    for (uint32_t k = 0; k < LOW_T; ++k) {
        matmul_block_fid<MathFidelity::HiFi2>(CB_LOW, CB_W, k, WD_T + k * K_T, 0, K_T, 1, LOW_T);
    }
    sigmoid_tile_init();
    for (uint32_t i = 0; i < K_T; ++i) {
        sigmoid_tile(i);
    }
    reconfig_full_operand_srca(CB_XS);
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_XS);
    for (uint32_t i = 0; i < K_T; ++i) {
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_XS, i, i);
    }
    add_binary_tile_init();
    for (uint32_t s = 1; s < S; ++s) {
        for (uint32_t j = 0; j < NCOL; ++j) {
            add_binary_tile(j, s * NCOL + j, j);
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

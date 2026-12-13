// Compute side of tail.hpp.
#pragma once
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "tail.hpp"

// One norm round of a worker: `cb_in` holds `cols` tiles of y and is consumed.
template <uint32_t R>
FORCE_INLINE void norm_round(uint32_t cb_in, uint32_t cb_out, uint32_t cols, uint32_t scalar_bits) {
    constexpr Round round = ROUND[R];
    cb_wait_front(cb_in, cols);
    // the elementwise sum of the squared tiles; the hub reduces it over the columns
    reconfig_full_operand(cb_in, cb_in);
    mul_init(cb_in, cb_in);
    pack_reconfig_data_format(CB_SQ);
    cb_reserve_back(CB_SQ, 1);
    tile_regs_acquire();
    for (uint32_t c = 0; c < cols; ++c) {
        mul_tiles(cb_in, cb_in, c, c, 0);  // accumulates in dest
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_SQ);
    tile_regs_release();
    cb_push_back(CB_SQ, 1);

    cb_wait_front(CB_INV, 1);
    for (uint32_t o = 0; o < round.outs; ++o) {
        tile_regs_acquire();
        reconfig_full_operand(cb_in, CB_INV);
        mul_bcast_cols_init(cb_in, CB_INV);
        for (uint32_t c = 0; c < cols; ++c) {
            mul_tiles_bcast_cols(cb_in, CB_INV, c, 0, c);
        }
        if (o < round.gammas) {
            cb_wait_front(CB_G, cols);
            reconfig_full_operand_srca(CB_G);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_G);
            for (uint32_t c = 0; c < cols; ++c) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_G, c, c);
            }
        }
        if constexpr (round.residual) {
            cb_wait_front(CB_RES, cols);
            reconfig_full_operand_srca(CB_RES);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_RES);
            for (uint32_t c = 0; c < cols; ++c) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_RES, c, c);
            }
        }
        if constexpr (round.scalar) {  // SFPU ops come after the last FPU write of the window
            binop_with_scalar_tile_init();
            for (uint32_t c = 0; c < cols; ++c) {
                mul_unary_tile(c, scalar_bits);
            }
        }
        tile_regs_commit();
        if (o < round.gammas) {
            cb_pop_front(CB_G, cols);
        }
        if constexpr (round.residual) {
            cb_pop_front(CB_RES, cols);
        }
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        if constexpr (round.write) {
            cb_reserve_back(cb_out, cols);
            for (uint32_t c = 0; c < cols; ++c) {
                pack_tile(c, cb_out);
            }
            cb_push_back(cb_out, cols);
        }
        if constexpr (round.feed) {
            cb_reserve_back(CB_Z, cols);
            for (uint32_t c = 0; c < cols; ++c) {
                pack_tile(c, CB_Z);
            }
            cb_push_back(CB_Z, cols);
        }
        tile_regs_release();
    }
    cb_pop_front(CB_INV, 1);
    cb_pop_front(cb_in, cols);
}

FORCE_INLINE void norm_rounds(uint32_t cb_out, uint32_t cols, uint32_t scalar_bits) {
    if constexpr (ROUNDS > 0) {
        norm_round<0>(CB_Y, cb_out, cols, scalar_bits);
    }
    if constexpr (ROUNDS > 1) {
        norm_round<1>(CB_Z, cb_out, cols, scalar_bits);
    }
    if constexpr (ROUNDS > 2) {
        norm_round<2>(CB_Z, cb_out, cols, scalar_bits);
    }
}

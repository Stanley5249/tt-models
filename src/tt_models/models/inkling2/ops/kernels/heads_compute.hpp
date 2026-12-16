// Steps of the compute kernels of heads.hpp.
#pragma once
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "../../../../common/ops/kernels/matmul_fidelity.hpp"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "heads.hpp"
#include "live.hpp"

// Pushes the sum over `count` tiles of their squares.
void push_square(uint32_t cb, uint32_t first, uint32_t count) {
    reconfig_full_operand(cb, cb);
    mul_init(cb, cb);
    pack_reconfig_data_format(CB_SQUARE);
    cb_reserve_back(CB_SQUARE, 1);
    tile_regs_acquire();
    for (uint32_t t = first; t < first + count; ++t) {
        mul_tiles(cb, cb, t, t, 0);  // adds to what dest holds
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_SQUARE);
    tile_regs_release();
    cb_push_back(CB_SQUARE, 1);
}

// Pushes min(factor / sqrt(sum scale + epsilon), most) for the sum of every row of CB_SQUARE. args: these four numbers.
void push_scale(uint32_t args) {
    cb_wait_front(CB_SQUARE, 1);
    cb_wait_front(CB_ONES, 1);
    reconfig_full_operand(CB_ONES, CB_SQUARE);
    matmul_block_init_fid<MathFidelity::HiFi3>(CB_SQUARE, CB_ONES, 0, 1, 1, 1);
    pack_reconfig_data_format(CB_SCALE);
    cb_reserve_back(CB_SCALE, 1);
    tile_regs_acquire();
    matmul_block_fid<MathFidelity::HiFi3>(CB_SQUARE, CB_ONES, 0, 0, 0, 1, 1, 1);
    inverse_norm_init();
    clip_live(
        0,
        get_arg_val<uint32_t>(args),
        get_arg_val<uint32_t>(args + 1),
        get_arg_val<uint32_t>(args + 2),
        get_arg_val<uint32_t>(args + 3));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_SCALE);
    tile_regs_release();
    cb_push_back(CB_SCALE, 1);
    cb_pop_front(CB_SQUARE, 1);
}

// CB_OUT = `count` tiles of `cb` from `first` on, times CB_SCALE, and times CB_TAU with `tau`.
void push_scaled(uint32_t cb, uint32_t first, uint32_t count, bool tau) {
    if (tau) {
        // the product of both factors, at the back of CB_SCALE
        cb_wait_front(CB_TAU, 1);
        cb_wait_front(CB_SCALE, 1);
        reconfig_full_operand(CB_SCALE, CB_TAU);
        mul_init(CB_SCALE, CB_TAU);
        pack_reconfig_data_format(CB_SCALE);
        cb_reserve_back(CB_SCALE, 1);
        tile_regs_acquire();
        mul_tiles(CB_SCALE, CB_TAU, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_SCALE);
        tile_regs_release();
        cb_push_back(CB_SCALE, 1);
        cb_pop_front(CB_SCALE, 1);
    }
    cb_wait_front(CB_SCALE, 1);
    reconfig_full_operand(cb, CB_SCALE);
    mul_bcast_cols_init(cb, CB_SCALE);
    pack_reconfig_data_format(CB_OUT);
    pack_init(CB_OUT);  // keys are packed as whole tiles
    cb_reserve_back(CB_OUT, count);
    tile_regs_acquire();
    for (uint32_t t = 0; t < count; ++t) {
        mul_tiles_bcast_cols(cb, CB_SCALE, first + t, 0, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < count; ++t) {
        pack_tile(t, CB_OUT);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, count);
    cb_pop_front(CB_SCALE, 1);
}

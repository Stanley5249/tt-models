// Mixes the sources, blends the loop message and normalizes the result (see read.hpp).
// compile-time args: read.hpp's
// runtime args: [1 / width as float bits, epsilon as float bits]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "../../../../common/ops/kernels/matmul_fidelity.hpp"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "read.hpp"

constexpr MathFidelity FIDELITY = MathFidelity::HiFi3;
constexpr uint32_t DEST = 8;

// Packs dest tiles 0 to count - 1 at `at` of a reserved buffer, or adds them to what it holds.
void pack_to(uint32_t cb, uint32_t at, uint32_t count, bool add = false, uint32_t from = 0) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    pack_reconfig_l1_acc(add);
    for (uint32_t t = 0; t < count; ++t) {
        pack_tile<true>(from + t, cb, at + t);
    }
    pack_reconfig_l1_acc(0);
    tile_regs_release();
}

// Pushes this core's part of the sum of squares of W tiles.
void square_sum(uint32_t cb, uint32_t first) {
    reconfig_data_format(cb, cb);
    mul_init(cb, cb);
    cb_reserve_back(CB_SQUARE, W);
    tile_regs_acquire();
    for (uint32_t w = 0; w < W; ++w) {
        mul_tiles(cb, cb, first + w, first + w, w);
    }
    pack_to(CB_SQUARE, 0, W);
    cb_push_back(CB_SQUARE, W);
    cb_wait_front(CB_SQUARE, W);
    reconfig_data_format(CB_SCALER, CB_SQUARE);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQUARE, CB_SCALER, CB_PART);
    cb_reserve_back(CB_PART, 1);
    tile_regs_acquire();
    for (uint32_t w = 0; w < W; ++w) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQUARE, CB_SCALER, w, 0, 0);
    }
    reduce_uninit(CB_SQUARE);
    pack_to(CB_PART, 0, 1);
    cb_push_back(CB_PART, 1);
    cb_pop_front(CB_SQUARE, W);
}

// dest tile i = the sum over the cores of number `first` + i.
void add_cores(uint32_t first, uint32_t count) {
    reconfig_data_format(CB_SCALER, CB_ALL);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_ALL, CB_SCALER, CB_MIX);
    for (uint32_t k = 0; k < count; ++k) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_ALL, CB_SCALER, first + k, 0, k);
    }
    reduce_uninit(CB_ALL);
}

// Dest tiles 0 to count - 1: from a sum of squares to the factor that normalizes the row.
void inverse_norm(uint32_t count) {
    binop_with_scalar_tile_init();
    for (uint32_t t = 0; t < count; ++t) {
        mul_unary_tile(t, get_arg_val<uint32_t>(0));
        add_unary_tile(t, get_arg_val<uint32_t>(1));
    }
    rsqrt_tile_init();
    for (uint32_t t = 0; t < count; ++t) {
        rsqrt_tile<RsqrtMode::Default>(t);
    }
}

// Dest tiles first to first + count - 1: softmax over the tiles.
void softmax(uint32_t first, uint32_t count) {
    constexpr uint32_t SUM = DEST - 1;
    exp_tile_init();
    for (uint32_t t = first; t < first + count; ++t) {
        exp_tile(t, VectorMode::R);
    }
    add_binary_tile_init();
    add_binary_tile(first, first + 1, SUM, VectorMode::R);
    for (uint32_t t = first + 2; t < first + count; ++t) {
        add_binary_tile(SUM, t, SUM, VectorMode::R);
    }
    recip_tile_init();
    recip_tile(SUM);
    mul_binary_tile_init();
    for (uint32_t t = first; t < first + count; ++t) {
        mul_binary_tile(t, SUM, t, VectorMode::R);
    }
}

// cb = the sum of `count` sources from `first` on, each times its weight.
void mix(uint32_t cb, uint32_t first, uint32_t count) {
    cb_reserve_back(cb, W);
    for (uint32_t s = first; s < first + count; ++s) {
        reconfig_data_format(CB_X, CB_MIX);
        mul_bcast_cols_init(CB_X, CB_MIX);
        tile_regs_acquire();
        for (uint32_t w = 0; w < W; ++w) {
            mul_tiles_bcast_cols(CB_X, CB_MIX, s * W + w, s, w);
        }
        pack_to(cb, 0, W, s != first);
    }
    cb_push_back(cb, W);
    cb_wait_front(cb, W);
}

void blend() {
    square_sum(CB_DEST, 0);
    square_sum(CB_MESSAGE, 0);
    cb_wait_front(CB_DOWN, 2 * W * INNER);
    cb_wait_front(CB_UP, 2 * W * INNER);
    cb_reserve_back(CB_INNER, 2 * INNER);
    tile_regs_acquire();
    for (uint32_t side = 0; side < 2; ++side) {
        const uint32_t cb = side == 0 ? CB_DEST : CB_MESSAGE;
        reconfig_data_format(CB_DOWN, cb);
        matmul_block_init_fid<FIDELITY>(cb, CB_DOWN, 0, INNER, 1, W);
        for (uint32_t w = 0; w < W; ++w) {
            matmul_block_fid<FIDELITY>(cb, CB_DOWN, w, (side * W + w) * INNER, side * INNER, INNER, 1, W);
        }
    }
    pack_to(CB_INNER, 0, 2 * INNER);
    cb_push_back(CB_INNER, 2 * INNER);

    cb_wait_front(CB_ALL, 2);
    cb_wait_front(CB_INNERS, CORES * 2 * INNER);
    cb_reserve_back(CB_SCALE, 2);
    tile_regs_acquire();
    add_cores(0, 2);
    inverse_norm(2);
    pack_to(CB_SCALE, 0, 2);
    cb_push_back(CB_SCALE, 2);
    cb_wait_front(CB_SCALE, 2);
    cb_pop_front(CB_ALL, 2);

    cb_reserve_back(CB_SUM, 2 * INNER);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_INNERS);
    copy_init(CB_INNERS);
    for (uint32_t t = 0; t < 2 * INNER; ++t) {
        copy_tile(CB_INNERS, t, t);
    }
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_INNERS);
    for (uint32_t i = 2 * INNER; i < CORES * 2 * INNER; ++i) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_INNERS, i, i % (2 * INNER));
    }
    pack_to(CB_SUM, 0, 2 * INNER);
    cb_push_back(CB_SUM, 2 * INNER);
    cb_wait_front(CB_SUM, 2 * INNER);

    // Normalizing after the projection gives the same as before it.
    cb_reserve_back(CB_SMALL, INNER);
    reconfig_data_format(CB_SUM, CB_SCALE);
    mul_bcast_cols_init(CB_SUM, CB_SCALE);
    for (uint32_t side = 0; side < 2; ++side) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < INNER; ++t) {
            mul_tiles_bcast_cols(CB_SUM, CB_SCALE, side * INNER + t, side, t);
        }
        pack_to(CB_SMALL, 0, INNER, side != 0);
    }
    cb_push_back(CB_SMALL, INNER);
    cb_wait_front(CB_SMALL, INNER);

    cb_reserve_back(CB_CHANGE, 2 * W);
    for (uint32_t side = 0; side < 2; ++side) {
        reconfig_data_format(CB_UP, CB_SMALL);
        matmul_block_init_fid<FIDELITY>(CB_SMALL, CB_UP, 0, W, 1, INNER);
        tile_regs_acquire();
        for (uint32_t i = 0; i < INNER; ++i) {
            matmul_block_fid<FIDELITY>(CB_SMALL, CB_UP, i, (2 * i + side) * W, 0, W, 1, INNER);
        }
        tanh_tile_init();
        for (uint32_t w = 0; w < W; ++w) {
            tanh_tile(w);
        }
        pack_to(CB_CHANGE, side * W, W);
    }
    cb_push_back(CB_CHANGE, 2 * W);
    cb_wait_front(CB_CHANGE, 2 * W);

    cb_reserve_back(CB_BLEND, W);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_DEST);
    copy_init(CB_DEST);
    for (uint32_t w = 0; w < W; ++w) {
        copy_tile(CB_DEST, w, w);
    }
    pack_to(CB_BLEND, 0, W);
    for (uint32_t side = 0; side < 2; ++side) {
        const uint32_t cb = side == 0 ? CB_DEST : CB_MESSAGE;
        reconfig_data_format(CB_CHANGE, cb);
        mul_init(CB_CHANGE, cb);
        tile_regs_acquire();
        for (uint32_t w = 0; w < W; ++w) {
            mul_tiles(CB_CHANGE, cb, side * W + w, w, w);
        }
        pack_to(CB_BLEND, 0, W, true);
    }
    cb_push_back(CB_BLEND, W);
    cb_wait_front(CB_BLEND, W);
}

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_SCALER, CB_OUT);
    cb_wait_front(CB_SCALER, 1);
    cb_wait_front(CB_X, (SOURCES + BANK) * W);
    cb_wait_front(CB_Q, (BANK ? 2 : 1) * W);
    square_sum(CB_X, (SOURCES - 1) * W);
    cb_reserve_back(CB_PART, SOURCES + BANK);
    reconfig_data_format(CB_Q, CB_X);
    matmul_block_init_fid<FIDELITY>(CB_X, CB_Q, 0, 1, 1, W);
    tile_regs_acquire();
    for (uint32_t s = 0; s < SOURCES + BANK; ++s) {
        for (uint32_t w = 0; w < W; ++w) {
            matmul_block_fid<FIDELITY>(CB_X, CB_Q, s * W + w, (s < SOURCES ? 0 : W) + w, s, 1, 1, W);
        }
    }
    pack_to(CB_PART, 0, SOURCES + BANK);
    cb_push_back(CB_PART, SOURCES + BANK);

    cb_wait_front(CB_ALL, SCALARS);
    cb_reserve_back(CB_MIX, SOURCES + BANK);
    tile_regs_acquire();
    add_cores(0, 1 + SOURCES);
    inverse_norm(1);
    mul_binary_tile_init();
    mul_binary_tile(SOURCES, 0, SOURCES, VectorMode::R);
    softmax(1, SOURCES);
    mul_binary_tile(SOURCES, 0, SOURCES, VectorMode::R);
    pack_to(CB_MIX, 0, SOURCES, false, 1);
    if constexpr (BANK != 0) {
        tile_regs_acquire();
        add_cores(1 + SOURCES, BANK);
        softmax(0, BANK);
        pack_to(CB_MIX, SOURCES, BANK);
    }
    cb_push_back(CB_MIX, SOURCES + BANK);
    cb_wait_front(CB_MIX, SOURCES + BANK);
    cb_pop_front(CB_ALL, SCALARS);

    constexpr uint32_t result = BANK ? CB_BLEND : CB_DEST;
    mix(CB_DEST, 0, SOURCES);
    if constexpr (BANK != 0) {
        mix(CB_MESSAGE, SOURCES, BANK);
        blend();
    }
    square_sum(result, 0);

    cb_wait_front(CB_ALL, 1);
    cb_reserve_back(CB_SCALE, 1);
    tile_regs_acquire();
    add_cores(0, 1);
    inverse_norm(1);
    pack_to(CB_SCALE, 0, 1);
    // blend() leaves its two factors at the front.
    constexpr uint32_t scale = BANK ? 2 : 0;
    cb_push_back(CB_SCALE, 1);
    cb_wait_front(CB_SCALE, scale + 1);
    cb_wait_front(CB_WEIGHT, W);
    cb_reserve_back(CB_OUT, W);
    tile_regs_acquire();
    reconfig_data_format(result, CB_SCALE);
    mul_bcast_cols_init(result, CB_SCALE);
    for (uint32_t w = 0; w < W; ++w) {
        mul_tiles_bcast_cols(result, CB_SCALE, w, scale, w);
    }
    reconfig_data_format_srca(CB_WEIGHT);
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_WEIGHT);
    for (uint32_t w = 0; w < W; ++w) {
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_WEIGHT, w, w);
    }
    pack_to(CB_OUT, 0, W);
    cb_push_back(CB_OUT, W);
}

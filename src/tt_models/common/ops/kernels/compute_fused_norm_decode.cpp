// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t CB_X = 0, CB_G = 2, CB_SCALER = 6, CB_SQ = 7;
constexpr uint32_t CB_PART = 8, CB_RECV = 9, CB_INV = 10, CB_OUT = 16;
constexpr uint32_t PER = get_compile_time_arg_val(0);
constexpr uint32_t RT = get_compile_time_arg_val(1);

// x^2 of the `per` tiles of CB_X (fp32) into cb_sq, then their row sums into one fp32 partial tile of cb_part
FORCE_INLINE void partial_row_sums() {
    CircularBuffer csq(CB_SQ), cp(CB_PART), cs(CB_SCALER);
    reconfig_data_format(CB_X, CB_X);
    mul_init(CB_X, CB_X);
    pack_reconfig_data_format(CB_SQ);
    csq.reserve_back(PER);
    tile_regs_acquire();
    for (uint32_t c = 0; c < PER; ++c) {
        mul_tiles(CB_X, CB_X, c, c, c);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < PER; ++c) {
        pack_tile(c, CB_SQ, c);
    }
    tile_regs_release();
    csq.push_back(PER);
    csq.wait_front(PER);
    cs.wait_front(1);
    reconfig_data_format(CB_SCALER, CB_SQ);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_SCALER, CB_PART);
    tile_regs_acquire();
    for (uint32_t c = 0; c < PER; ++c) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_SCALER, c, 0, 0);
    }
    reduce_uninit(CB_SQ);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_PART);
    cp.reserve_back(1);
    pack_tile(0, CB_PART, 0);
    cp.push_back(1);
    tile_regs_release();
    csq.pop_front(PER);
}

void kernel_main() {
    const uint32_t eps_bits = get_arg_val<uint32_t>(0);
    const uint32_t inv_w_bits = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(CB_X, CB_SCALER, CB_OUT);
    CircularBuffer cx(CB_X), cg(CB_G), cr(CB_RECV), ci(CB_INV), cs(CB_SCALER), co(CB_OUT);
    cx.wait_front(PER);
    partial_row_sums();

    // Reduce the exchanged partials in core order.
    cr.wait_front(RT);
    ci.reserve_back(1);
    reconfig_data_format(CB_SCALER, CB_RECV);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_RECV, CB_SCALER, CB_INV);
    tile_regs_acquire();
    for (uint32_t t = 0; t < RT; ++t) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_RECV, CB_SCALER, t, 0, 0);
    }
    reduce_uninit(CB_RECV);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_w_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Default>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_INV);
    pack_tile(0, CB_INV, 0);
    tile_regs_release();
    ci.push_back(1);
    cr.pop_front(RT);
    ci.wait_front(1);
    cg.wait_front(PER);

    // Multiply by the inverse RMS and gamma before the single bf16 pack.
    tile_regs_acquire();
    reconfig_data_format(CB_X, CB_INV);
    mul_bcast_cols_init(CB_X, CB_INV);
    for (uint32_t c = 0; c < PER; ++c) {
        mul_tiles_bcast_cols(CB_X, CB_INV, c, 0, c);
    }
    reconfig_data_format_srca(CB_G);
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_G);
    for (uint32_t c = 0; c < PER; ++c) {
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_G, c, c);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    co.reserve_back(PER);
    for (uint32_t c = 0; c < PER; ++c) {
        pack_tile(c, CB_OUT, c);
    }
    co.push_back(PER);
    tile_regs_release();
    ci.pop_front(1);
    cx.pop_front(PER);
    cg.pop_front(PER);
    cs.pop_front(1);
}

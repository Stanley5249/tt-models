// Scores, their exponentials, and the weighted sums of the values (see attend.hpp).
// compile-time args: attend.hpp's. runtime args: [unit, shard]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "../../../../common/ops/kernels/matmul_fidelity.hpp"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "attend.hpp"
#include "rows.hpp"
#ifdef STEP
#include "live.hpp"
#endif

constexpr MathFidelity FIDELITY = MM_FIDELITY;

void exp_tiles(uint32_t count) {
#ifdef STEP
    softmax_init();
    for (uint32_t t = 0; t < count; ++t) {
        exp_live(t);
    }
#else
    exp_tile_init();
    for (uint32_t t = 0; t < count; ++t) {
        exp_tile(t);
    }
#endif
}

// CB_W = exp(scores) of query head h for the `n` key tiles of a chunk; `column`: their place in the table.
void score(uint32_t h, uint32_t n, bool near, uint32_t column) {
    reconfig_full_operand(CB_K, CB_Q);
    pack_reconfig_data_format(CB_W);
    matmul_block_init_fid<FIDELITY>(CB_Q, CB_K, 1, n, 1, DT);
    cb_reserve_back(CB_W, CHUNK);
    tile_regs_acquire();
    for (uint32_t d = 0; d < DT; ++d) {
        matmul_block_fid<FIDELITY>(CB_Q, CB_K, h * DT + d, d * CHUNK, 0, n, 1, DT);
    }
    if (near) {
        for (uint32_t i = 0; i < NEAR_IN; ++i) {
            matmul_block_fid<FIDELITY>(CB_X, CB_TABLE, h * NEAR_IN + i, i * WINDOW + column, 0, n, 1, NEAR_IN);
        }
    }
    exp_tiles(n);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < n; ++t) {
        pack_tile(t, CB_W);
    }
    tile_regs_release();
    cb_push_back(CB_W, CHUNK);
}

// CB_ACC[h] += CB_W @ [values | ones]
void accumulate(uint32_t h, uint32_t n, bool first) {
    cb_wait_front(CB_W, CHUNK);
    reconfig_full_operand(CB_V, CB_W);
    pack_reconfig_data_format(CB_ACC);
    matmul_block_init_fid<FIDELITY>(CB_W, CB_V, 0, VT, 1, n);
    tile_regs_acquire();
    for (uint32_t k = 0; k < n; ++k) {
        matmul_block_fid<FIDELITY>(CB_W, CB_V, k, k * VT, 0, VT, 1, n);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_l1_acc(first ? 0 : 1);
    for (uint32_t t = 0; t < VT; ++t) {
        pack_tile<true>(t, CB_ACC, h * VT + t);
    }
    pack_reconfig_l1_acc(0);
    tile_regs_release();
    cb_pop_front(CB_W, CHUNK);
}

// CB_OUT = sums / (sum of the weights + exp(sink))
void finish(uint32_t h) {
    pack_reconfig_data_format(CB_OUT);
    cb_reserve_back(CB_OUT, DT);
    tile_regs_acquire();
    reconfig_full_operand_srca(CB_SINK);
    copy_init(CB_SINK);
    copy_tile(CB_SINK, h, VT);
    reconfig_full_operand_srca(CB_ACC);
    copy_init(CB_ACC);
    for (uint32_t t = 0; t < VT; ++t) {
        copy_tile(CB_ACC, h * VT + t, t);
    }
#ifdef STEP
    softmax_init();
    weigh_live<DT>(0);
#ifdef ROW_TILES
    reconfig_full_operand_srca(CB_GATE);
    copy_init(CB_GATE);
    for (uint32_t t = 0; t < DT; ++t) {
        copy_tile(CB_GATE, h * DT + t, DT + t);
    }
    softmax_init();
    gate_live<DT>(0);
#endif
#else
    exp_tile_init();
    exp_tile(VT);
    add_binary_tile_init();
    add_binary_tile(VT, DT, DT);
    recip_tile_init();
    recip_tile(DT);
    mul_binary_tile_init();
    for (uint32_t t = 0; t < DT; ++t) {
        mul_binary_tile(t, DT, t);
    }
#endif
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < DT; ++t) {
        pack_tile(t, CB_OUT);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, DT);
}

// Adds the sums of another job to CB_ACC.
void add_sums() {
    reconfig_full_operand_srca(CB_SUMS);
    pack_reconfig_data_format(CB_ACC);
    copy_init(CB_SUMS);
    cb_wait_front(CB_SUMS, SUMS);
    pack_reconfig_l1_acc(1);
    for (uint32_t h = 0; h < HEADS; ++h) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < VT; ++t) {
            copy_tile(CB_SUMS, h * VT + t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < VT; ++t) {
            pack_tile<true>(t, CB_ACC, h * VT + t);
        }
        tile_regs_release();
    }
    pack_reconfig_l1_acc(0);
    cb_pop_front(CB_SUMS, SUMS);
}

void kernel_main() {
    const uint32_t unit = get_arg_val<uint32_t>(0);
    const uint32_t shard = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_K, CB_W);
    cb_wait_front(CB_PARTS, 1);
    const uint32_t part = unit % PARTS * sizeof(Part) / 4;
    const uint32_t count = read_tile_value(CB_PARTS, 0, part + 5);
    if (count == 0) {
        return;
    }
    const Keys keys =
        keys_of(read_tile_value(CB_PARTS, 0, part + 1), read_tile_value(CB_PARTS, 0, part + 4), count, shard);
    if (keys.lo == keys.hi) {
        return;
    }
    cb_wait_front(CB_TABLE, NEAR_IN * WINDOW);
    cb_wait_front(CB_Q, HEADS * DT);
    cb_wait_front(CB_X, HEADS * NEAR_IN);
    cb_wait_front(CB_SINK, HEADS);
    cb_reserve_back(CB_ACC, SUMS);
    for (uint32_t k = keys.lo; k < keys.hi;) {
        const uint32_t end = chunk_end(keys, k);
        const bool near = k >= keys.near;
        cb_wait_front(CB_K, DT * CHUNK);
        cb_wait_front(CB_V, VT * CHUNK);
        for (uint32_t h = 0; h < HEADS; ++h) {
            score(h, end - k, near, near ? k - keys.column0 : 0);
            accumulate(h, end - k, k == keys.lo);
        }
        cb_pop_front(CB_K, DT * CHUNK);
        cb_pop_front(CB_V, VT * CHUNK);
        k = end;
    }
    for (uint32_t round = 0; (1u << round) < SHARDS && (shard >> round & 1) == 0; ++round) {
        if (receives(shard, round, keys.jobs)) {
            add_sums();
        }
    }
    cb_push_back(CB_ACC, SUMS);
    if (shard != 0) {
        return;  // the writer sends them
    }
    cb_wait_front(CB_ACC, SUMS);
#ifdef ROW_TILES
    cb_wait_front(CB_GATE, HEADS * DT);
#endif
    for (uint32_t h = 0; h < HEADS; ++h) {
        finish(h);
    }
}

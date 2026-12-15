// Prefill attention: scores, their exponentials, and the weighted sums of the values (see attend.hpp).
// compile-time args: attend.hpp's, then [PARTS]
// runtime args: [first unit, units]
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

constexpr uint32_t PARTS = get_compile_time_arg_val(7);
constexpr MathFidelity FIDELITY = MM_FIDELITY;

// exp of the rows in use. Two iterations cover the first four rows of a face.
void exp_rows(uint32_t tile) {
    if constexpr (SINGLE) {
        exp_tile<false, false, InputClamping::ClampToNegative, 2>(tile, VectorMode::R);
    } else {
        exp_tile(tile);
    }
}

// CB_W = exp(scores) of query head h for the `n` key tiles of a chunk; `column`: their place in the table.
void score(uint32_t h, uint32_t n, bool near, uint32_t column) {
    reconfig_data_format(CB_K, CB_Q);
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
    exp_tile_init();
    for (uint32_t t = 0; t < n; ++t) {
        exp_rows(t);
    }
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
    reconfig_data_format(CB_V, CB_W);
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
    reconfig_data_format_srca(CB_SINK);
    copy_init(CB_SINK);
    copy_tile(CB_SINK, h, VT);
    reconfig_data_format_srca(CB_ACC);
    copy_init(CB_ACC);
    for (uint32_t t = 0; t < VT; ++t) {
        copy_tile(CB_ACC, h * VT + t, t);
    }
    exp_tile_init();
    exp_rows(VT);
    add_binary_tile_init();
    add_binary_tile(VT, DT, DT);
    recip_tile_init();
    recip_tile(DT);
    mul_binary_tile_init();
    for (uint32_t t = 0; t < DT; ++t) {
        mul_binary_tile(t, DT, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < DT; ++t) {
        pack_tile(t, CB_OUT);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, DT);
}

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t units = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_K, CB_W);
    cb_wait_front(CB_PARTS, 1);
    for (uint32_t u = first; u < first + units; ++u) {
        const uint32_t part = u % PARTS * sizeof(Part) / 4;
        if (read_tile_value(CB_PARTS, 0, part + 5) == 0) {  // count
            continue;
        }
        const Keys keys = keys_of(read_tile_value(CB_PARTS, 0, part + 1));
        cb_wait_front(CB_TABLE, NEAR_IN * WINDOW);
        cb_wait_front(CB_Q, HEADS * DT);
        cb_wait_front(CB_X, HEADS * NEAR_IN);
        cb_wait_front(CB_SINK, HEADS);
        cb_reserve_back(CB_ACC, HEADS * VT);
        for (uint32_t k = keys.lo; k < keys.hi;) {
            const uint32_t end = chunk_end(keys, k);
            const bool near = k >= keys.near;
            cb_wait_front(CB_K, DT * CHUNK);
            cb_wait_front(CB_V, VT * CHUNK);
            for (uint32_t h = 0; h < HEADS; ++h) {
                // the table's last column is the tile of the query itself
                score(h, end - k, near, near ? k + WINDOW - keys.hi : 0);
                accumulate(h, end - k, k == keys.lo);
            }
            cb_pop_front(CB_K, DT * CHUNK);
            cb_pop_front(CB_V, VT * CHUNK);
            k = end;
        }
        cb_push_back(CB_ACC, HEADS * VT);
        cb_wait_front(CB_ACC, HEADS * VT);
        for (uint32_t h = 0; h < HEADS; ++h) {
            finish(h);
        }
        cb_pop_front(CB_ACC, HEADS * VT);
        cb_pop_front(CB_Q, HEADS * DT);
        cb_pop_front(CB_X, HEADS * NEAR_IN);
        cb_pop_front(CB_SINK, HEADS);
        if (SINGLE) {
            cb_pop_front(CB_TABLE, NEAR_IN * WINDOW);
        }
    }
}

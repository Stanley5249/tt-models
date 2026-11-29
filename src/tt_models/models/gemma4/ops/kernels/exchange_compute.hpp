// Compute side of exchange.hpp: out = local partial + remote partial, in fp32.
#pragma once
#include "api/compute/eltwise_binary_sfpu.h"
#include "exchange.hpp"

// `cb_acc` holds `cols` fp32 tiles of the local partial (unpacked to dest, all 32 bits).
FORCE_INLINE void publish_partial(uint32_t cb_acc, uint32_t cols) {
    cb_wait_front(cb_acc, cols);
    reconfig_full_operand_srca(cb_acc);
    copy_init(cb_acc);
    pack_reconfig_data_format(CB_PART);
    cb_reserve_back(CB_PART, cols);
    tile_regs_acquire();
    for (uint32_t t = 0; t < cols; ++t) {
        copy_tile(cb_acc, t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < cols; ++t) {
        pack_tile(t, CB_PART);
    }
    tile_regs_release();
    cb_push_back(CB_PART, cols);
}

FORCE_INLINE void add_remote(uint32_t cb_acc, uint32_t cb_out, uint32_t cols) {
    cb_wait_front(CB_REMOTE, cols);
    pack_reconfig_data_format(cb_out);
    cb_reserve_back(cb_out, cols);
    tile_regs_acquire();
    copy_init(cb_acc);
    for (uint32_t t = 0; t < cols; ++t) {
        copy_tile(cb_acc, t, t);
    }
    copy_init(CB_REMOTE);
    for (uint32_t t = 0; t < cols; ++t) {
        copy_tile(CB_REMOTE, t, cols + t);
    }
    add_binary_tile_init();
    for (uint32_t t = 0; t < cols; ++t) {
        add_binary_tile(t, cols + t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < cols; ++t) {
        pack_tile(t, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, cols);
    cb_pop_front(CB_REMOTE, cols);
    cb_pop_front(cb_acc, cols);
}

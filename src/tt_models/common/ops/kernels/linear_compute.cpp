// Worker compute: out[block] = x @ weight[block], accumulated over all of K in dest.
#include <cstdint>
#include "api/compute/common.h"
#include "matmul_fidelity.hpp"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#ifdef BLOCK_MAX
#include "api/compute/binary_max_min.h"
#endif
#include "exchange_compute.hpp"
#include "tail_compute.hpp"
#include "linear_common.hpp"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t scalar_bits = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, EXCHANGE ? CB_ACC : CB_OUT);
    matmul_block_init_fid<MM_FIDELITY>(CB_X, CB_W, 0, COLS, 1, K_T);
    cb_wait_front(CB_X, INPUTS * K_T);
#if INPUTS > 1
    const uint32_t x = get_arg_val<uint32_t>(3) * K_T;
#else
    constexpr uint32_t x = 0;
#endif
#ifdef PREFETCHED
    UNPACK((get_local_cb_interface(CB_W).fifo_rd_ptr +=
            get_arg_val<uint32_t>(2) * get_local_cb_interface(CB_W).fifo_page_size));
#endif
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < K_T; k += CHUNK) {
            cb_wait_front(CB_W, CHUNK_T);
            for (uint32_t j = 0; j < CHUNK && k + j < K_T; ++j) {
                matmul_block_fid<MM_FIDELITY>(CB_X, CB_W, x + k + j, j * COLS, 0, COLS, 1, K_T);
            }
            cb_pop_front(CB_W, CHUNK_T);
        }
#ifdef BLOCK_MAX
        // the elementwise maximum of the block's column tiles, so the writer can skip most of them
        binary_max_tile_init();
        binary_max_tile(0, 1, COLS);
        for (uint32_t c = 2; c < COLS; ++c) {
            binary_max_tile(COLS, c, COLS);
        }
        cb_reserve_back(BLOCK_MAX, 1);
#endif
        tile_regs_commit();
        constexpr uint32_t cb_out = EXCHANGE ? CB_ACC : CB_OUT;
        cb_reserve_back(cb_out, COLS);
        tile_regs_wait();
        for (uint32_t c = 0; c < COLS; ++c) {
            pack_tile(c, cb_out);
        }
#ifdef BLOCK_MAX
        pack_tile(COLS, BLOCK_MAX);
        cb_push_back(BLOCK_MAX, 1);
#endif
        tile_regs_release();
        cb_push_back(cb_out, COLS);
#ifdef BLOCK_MAX
        matmul_block_init_fid<MM_FIDELITY>(CB_X, CB_W, 0, COLS, 1, K_T);
#endif
    }
    cb_pop_front(CB_X, INPUTS * K_T);
    if constexpr (EXCHANGE) {
        publish_partial(CB_ACC, COLS);
        add_remote(CB_ACC, ROUNDS > 0 ? CB_Y : CB_OUT, COLS);
        norm_rounds(CB_OUT, COLS, scalar_bits);
    }
}

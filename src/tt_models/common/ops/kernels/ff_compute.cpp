// Worker compute: h = w * gelu_tanh(x @ gate) * (x @ up) for its units, then
// out += h_all @ down for its output columns. One pass per batch of experts.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "matmul_fidelity.hpp"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "exchange_compute.hpp"
#include "ff_common.hpp"
#include "tail_compute.hpp"

#ifdef PREFETCHED
constexpr bool PREFETCH = true;
#else
constexpr bool PREFETCH = false;
#endif
constexpr uint32_t RING_SLOT = 24;                           // tiles that the prefetcher delivers at once
constexpr uint32_t GU_PART = PREFETCH ? RING_SLOT : GU_T;

void kernel_main() {
    const bool down_worker = get_arg_val<uint32_t>(0) != 0;
    const uint32_t scalar_bits = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_GU, CB_H);
    cb_wait_front(CB_X, ROWS * H_T);
    if constexpr (PREFETCH) {
        UNPACK((get_local_cb_interface(CB_GU).fifo_rd_ptr +=
                get_arg_val<uint32_t>(2) * get_local_cb_interface(CB_GU).fifo_page_size));
        UNPACK((get_local_cb_interface(CB_D).fifo_rd_ptr +=
                get_arg_val<uint32_t>(3) * get_local_cb_interface(CB_D).fifo_page_size));
    }
    bool first = true;
    while (true) {
        cb_wait_front(CB_CTL, 1);
        const uint32_t mine = read_tile_value(CB_CTL, 0, 0);
        const uint32_t nb = read_tile_value(CB_CTL, 0, 1);
        cb_pop_front(CB_CTL, 1);
        if (nb == 0) {
            break;
        }
        pack_reconfig_data_format(CB_H);
        for (uint32_t u = 0; u < mine; ++u) {
            cb_wait_front(CB_GU, GU_PART);
            reconfig_full_operand(CB_GU, CB_X);
            matmul_block_init_fid<MM_FIDELITY>(CB_X, CB_GU, 0, 2, ROWS, H_T);
            tile_regs_acquire();
            for (uint32_t i = 0; i < H_T; i += GU_PART / 2) {
                cb_wait_front(CB_GU, GU_PART);
                for (uint32_t j = 0; j < GU_PART / 2 && i + j < H_T; ++j) {
                    matmul_block_fid<MM_FIDELITY>(CB_X, CB_GU, i + j, 2 * j, 0, 2, ROWS, H_T);
                }
                cb_pop_front(CB_GU, GU_PART);
            }
            if constexpr (ROUTED) {
                cb_wait_front(CB_RW, ROWS);
                reconfig_full_operand_srca(CB_GU, CB_RW);
                copy_init(CB_RW);
                for (uint32_t r = 0; r < ROWS; ++r) {
                    copy_tile(CB_RW, r, 2 * ROWS + r);
                }
            }
#ifdef USE_SILU
            silu_tile_init();
            for (uint32_t r = 0; r < ROWS; ++r) {
                silu_tile(2 * r);
            }
#else
            gelu_tanh_tile_init<false>();
            for (uint32_t r = 0; r < ROWS; ++r) {
                gelu_tanh_tile<false>(2 * r);
            }
#endif
            mul_binary_tile_init();
            for (uint32_t r = 0; r < ROWS; ++r) {
                mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
                if constexpr (ROUTED) {
                    mul_binary_tile(2 * r, 2 * ROWS + r, 2 * r);
                }
            }
            tile_regs_commit();
            if constexpr (ROUTED) {
                cb_pop_front(CB_RW, ROWS);
            }
            cb_reserve_back(CB_H, ROWS);
            tile_regs_wait();
            for (uint32_t r = 0; r < ROWS; ++r) {
                pack_tile(2 * r, CB_H);
            }
            tile_regs_release();
            cb_push_back(CB_H, ROWS);
        }
        if (!down_worker) {
            continue;
        }
        const uint32_t k = nb * I_T;
        cb_wait_front(CB_HM, ROWS * BATCH * I_T);
        const uint32_t d_part = PREFETCH ? RING_SLOT : D_T;
        // The running sum goes back into dest with all its bits, so a token's result does not depend on
        // how the experts of the other tokens cut the sum into batches.
        tile_regs_acquire();
        if (!first) {
            cb_wait_front(CB_ACC, ROWS * DC);
            reconfig_full_operand_srca(CB_ACC);
            copy_init(CB_ACC);
            for (uint32_t t = 0; t < ROWS * DC; ++t) {
                copy_tile(CB_ACC, t, t);
            }
            cb_pop_front(CB_ACC, ROWS * DC);
        }
        reconfig_full_operand(CB_D, CB_HM);
        matmul_block_init_fid<MM_FIDELITY>(CB_HM, CB_D, 0, DC, ROWS, k);
        pack_reconfig_data_format(CB_ACC);
        for (uint32_t i = 0; i < k; i += d_part / DC) {
            cb_wait_front(CB_D, d_part);
            for (uint32_t j = 0; j < d_part / DC && i + j < k; ++j) {
                matmul_block_fid<MM_FIDELITY>(CB_HM, CB_D, i + j, DC * j, 0, DC, ROWS, k);
            }
            cb_pop_front(CB_D, d_part);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_ACC, ROWS * DC);
        for (uint32_t t = 0; t < ROWS * DC; ++t) {
            pack_tile(t, CB_ACC);
        }
        tile_regs_release();
        cb_push_back(CB_ACC, ROWS * DC);
        first = false;
        cb_pop_front(CB_HM, ROWS * BATCH * I_T);
    }
    cb_pop_front(CB_X, ROWS * H_T);
    if (down_worker) {
        if (first) {  // no expert was selected: the output is zero
            pack_reconfig_data_format(CB_ACC);
            cb_reserve_back(CB_ACC, ROWS * DC);
            tile_regs_acquire();
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < ROWS * DC; ++t) {
                pack_tile(t, CB_ACC);
            }
            tile_regs_release();
            cb_push_back(CB_ACC, ROWS * DC);
        }
        if constexpr (EXCHANGE) {
            publish_partial(CB_ACC, DC);
            add_remote(CB_ACC, ROUNDS > 0 ? CB_Y : CB_OUT, DC);
            norm_rounds(CB_OUT, DC, scalar_bits);
            return;
        }
        cb_wait_front(CB_ACC, ROWS * DC);
        reconfig_full_operand_srca(CB_ACC);
        copy_init(CB_ACC);
        pack_reconfig_data_format(CB_OUT);
        cb_reserve_back(CB_OUT, ROWS * DC);
        tile_regs_acquire();
        for (uint32_t t = 0; t < ROWS * DC; ++t) {
            copy_tile(CB_ACC, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < ROWS * DC; ++t) {
            pack_tile(t, CB_OUT);
        }
        tile_regs_release();
        cb_push_back(CB_OUT, ROWS * DC);
        cb_pop_front(CB_ACC, ROWS * DC);
    }
}

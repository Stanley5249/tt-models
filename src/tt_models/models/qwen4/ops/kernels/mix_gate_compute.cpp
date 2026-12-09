// mix_gate compute: mixed_j = sum_s sigmoid(u_s,j) * xn_s,j, two column tiles per dest window.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "mix_prefill.hpp"

constexpr uint32_t S = get_compile_time_arg_val(1);
constexpr uint32_t CJ = get_compile_time_arg_val(2);
constexpr uint32_t PAIR = 8 / S;  // column tiles per dest window

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_U, CB_N, CB_MIX);
    for (uint32_t k = 0; k < count; ++k) {
        cb_wait_front(CB_U, S * CJ);
        cb_wait_front(CB_N, S * CJ);
        cb_reserve_back(CB_MIX, CJ);
        for (uint32_t j = 0; j < CJ; j += PAIR) {
            tile_regs_acquire();
            reconfig_data_format_srca(CB_U);
            copy_init(CB_U);
            for (uint32_t p = 0; p < PAIR; ++p) {
                for (uint32_t s = 0; s < S; ++s) {
                    copy_tile(CB_U, s * CJ + j + p, p * S + s);
                }
            }
            sigmoid_tile_init();
            for (uint32_t i = 0; i < PAIR * S; ++i) {
                sigmoid_tile(i);
            }
            reconfig_full_operand_srca(CB_N);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_N);
            for (uint32_t p = 0; p < PAIR; ++p) {
                for (uint32_t s = 0; s < S; ++s) {
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_N, s * CJ + j + p, p * S + s);
                }
            }
            add_binary_tile_init();
            for (uint32_t p = 0; p < PAIR; ++p) {
                for (uint32_t s = 1; s < S; ++s) {
                    add_binary_tile(p * S, p * S + s, p * S);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_MIX);
            for (uint32_t p = 0; p < PAIR; ++p) {
                pack_tile(p * S, CB_MIX);
            }
            tile_regs_release();
        }
        cb_push_back(CB_MIX, CJ);
        cb_pop_front(CB_U, S * CJ);
        cb_pop_front(CB_N, S * CJ);
    }
}

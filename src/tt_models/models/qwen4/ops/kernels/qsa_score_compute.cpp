// QSA decode scores, compute: per cache block, relu(Q K^T) of every query row (4 r + h) and the block's 32 keys, then
// the head sums H S, which add a row's heads: row r's score of each key, in fp32. The group keys are columns 0-15.
// compile-time args: [QT, LANES]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/relu.h"
#include "qsa_score.hpp"

constexpr uint32_t QT = get_compile_time_arg_val(0);
constexpr uint32_t LANES = get_compile_time_arg_val(1);

void kernel_main() {
    using namespace qsa_score;
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_K, CB_S);
    cb_wait_front(CB_Q, QT * KT);
    cb_wait_front(CB_H, QT);
    for (uint32_t b = 0; b < LANES; ++b) {
        cb_wait_front(CB_CTL, 1);
        const uint32_t count = read_tile_value(CB_CTL, 0, 0);
        cb_pop_front(CB_CTL, 1);
        for (uint32_t k = 0; k < count; ++k) {
            cb_wait_front(CB_K, KT);
            reconfig_data_format(CB_K, CB_Q);  // srcA = the keys, srcB = the queries
            matmul_init(CB_Q, CB_K, /*transpose=*/1);
            pack_reconfig_data_format(CB_S);
            cb_reserve_back(CB_S, QT);
            for (uint32_t qt = 0; qt < QT; ++qt) {
                tile_regs_acquire();
                for (uint32_t c = 0; c < KT; ++c) {
                    matmul_tiles(CB_Q, CB_K, qt * KT + c, c, 0);
                }
                relu_tile_init();
                relu_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_S, qt);
                tile_regs_release();
                if (qt + 1 < QT) {
                    matmul_init(CB_Q, CB_K, /*transpose=*/1);
                }
            }
            cb_push_back(CB_S, QT);
            cb_pop_front(CB_K, KT);

            cb_wait_front(CB_S, QT);
            reconfig_data_format(CB_S, CB_H);  // srcA = the scores, srcB = the head sums
            matmul_init(CB_H, CB_S);
            pack_reconfig_data_format(CB_OUT);
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            for (uint32_t qt = 0; qt < QT; ++qt) {
                matmul_tiles(CB_H, CB_S, qt, qt, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_OUT, 0);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
            cb_pop_front(CB_S, QT);
        }
    }
}

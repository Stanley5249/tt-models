// QSA prefill scores, compute: per key tile, the head-summed relu(q . key) of the unit's 32 rows, in fp32.
// compile-time args: none; runtime args: [key tiles]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t CB_Q = 0, CB_K = 1, CB_OUT = 2;
constexpr uint32_t HEADS = 4, KT = 4;

void kernel_main() {
    const uint32_t kn = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_K, CB_OUT);
    cb_wait_front(CB_Q, HEADS * KT);
    for (uint32_t t = 0; t < kn; ++t) {
        cb_wait_front(CB_K, KT);
        cb_reserve_back(CB_OUT, 1);
        matmul_init(CB_Q, CB_K, /*transpose=*/1);
        tile_regs_acquire();
        for (uint32_t h = 0; h < HEADS; ++h) {
            for (uint32_t d = 0; d < KT; ++d) {
                matmul_tiles(CB_Q, CB_K, h * KT + d, d, h);
            }
        }
        relu_tile_init();
        for (uint32_t h = 0; h < HEADS; ++h) {
            relu_tile(h);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_push_back(CB_OUT, 1);
        cb_pop_front(CB_K, KT);
    }
}

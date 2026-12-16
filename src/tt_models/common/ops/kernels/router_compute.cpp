// Router matmul core: one column tile of x @ w, accumulated over all of K in dest.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "matmul_fidelity.hpp"

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_W = get_compile_time_arg_val(1);
constexpr uint32_t CB_LOGIT = get_compile_time_arg_val(2);
#ifndef LAYERS
#define LAYERS 1  // more for guesses (ops/guess.py)
#endif
constexpr uint32_t K_T = get_compile_time_arg_val(3);

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_LOGIT);
    matmul_block_init_fid<MathFidelity::HiFi3>(CB_X, CB_W, 0, 1, 1, K_T);
    for (uint32_t layer = 0; layer < LAYERS; ++layer) {
        cb_wait_front(CB_X, K_T);
        cb_wait_front(CB_W, K_T);
        tile_regs_acquire();
        for (uint32_t k = 0; k < K_T; ++k) {
            matmul_block_fid<MathFidelity::HiFi3>(CB_X, CB_W, k, k, 0, 1, 1, K_T);
        }
        tile_regs_commit();
        cb_reserve_back(CB_LOGIT, 1);
        tile_regs_wait();
        pack_tile(0, CB_LOGIT);
        tile_regs_release();
        cb_push_back(CB_LOGIT, 1);
        cb_pop_front(CB_X, K_T);
        cb_pop_front(CB_W, K_T);
    }
}

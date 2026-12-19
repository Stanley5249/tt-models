// Router matmul core: one column tile of x @ w, accumulated over all of K in dest.
// With BIAS, the experts are ranked by sigmoid(logit) + bias, and the sigmoids are their weights: the output is
// a tile of each.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "matmul_fidelity.hpp"
#ifdef BIAS
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "ranked_sigmoid.hpp"
constexpr uint32_t OUTS = 2;
#else
constexpr uint32_t OUTS = 1;
#endif

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_W = get_compile_time_arg_val(1);
constexpr uint32_t CB_LOGIT = get_compile_time_arg_val(2);
constexpr uint32_t K_T = get_compile_time_arg_val(3);

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_LOGIT);
    matmul_block_init_fid<MathFidelity::HiFi3>(CB_X, CB_W, 0, 1, 1, K_T);
    cb_wait_front(CB_X, K_T);
    cb_wait_front(CB_W, K_T);
    tile_regs_acquire();
    for (uint32_t k = 0; k < K_T; ++k) {
        matmul_block_fid<MathFidelity::HiFi3>(CB_X, CB_W, k, k, 0, 1, 1, K_T);
    }
#ifdef BIAS
    cb_wait_front(BIAS, 1);
    reconfig_full_operand_srca(BIAS);
    copy_init(BIAS);
    copy_tile(BIAS, 0, 1);
    ranked_sigmoid_init();
    ranked_sigmoid(0);
#endif
    tile_regs_commit();
    cb_reserve_back(CB_LOGIT, OUTS);
    tile_regs_wait();
    for (uint32_t t = 0; t < OUTS; ++t) {
        pack_tile(t, CB_LOGIT);
    }
    tile_regs_release();
    cb_push_back(CB_LOGIT, OUTS);
    cb_pop_front(CB_X, K_T);
    cb_pop_front(CB_W, K_T);
}

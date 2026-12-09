// QSA sparse prefill attention, compute: flash attention of a Q chunk (the 8 query heads of 32 pass rows, one tile
// row each) over the key tiles the reader streams, with the additive mask the planner builds. The upstream SDPA
// loop does the work (`sdpa_standard` of ttnn's compute_common.hpp): its K range per Q chunk comes from the
// planner's control buffer, the windowed narrowing that ttnn's mask block maps use.
// compile-time args: [SK]; runtime args: [units]
#include <cstdint>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"
#include "qsa_attend.hpp"

void kernel_main() {
    using namespace qsa_attend;
    constexpr uint32_t SK = get_compile_time_arg_val(0);  // key tiles per chunk
    constexpr uint32_t SCALE = get_compile_time_arg_val(1);  // fp32 bits of the softmax scale
    const uint32_t units = get_arg_val<uint32_t>(0);
    // subblocks for a dest of 4 tiles (fp32 accumulation): [8 x SK] scores and [8 x 8] outputs in 2 x 2 blocks
    constexpr uint32_t SUB_H = 2, SUB_W = 2;
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_K, CB_OUT);
    matmul_init(CB_Q, CB_K);
    sdpa_standard<
        CB_QK,
        CB_IDENTITY,
        CB_UNUSED,  // attention sink
        HEADS,  // Sq_chunk_t: a tile row of each head
        SK,
        DT,
        DT,
        false,  // attention sink
        false,  // causal
        true,  // provided mask
        false,
        false,
        SCALE,
        0,
        false,
        true,  // the K range of each Q chunk from CB_RANGE
        CB_RANGE>(
        1,  // Skt: the range overrides it
        DT,
        SUB_W,
        SUB_H,
        HEADS / SUB_H,
        SK / SUB_W,
        SK,
        SUB_W,
        SUB_H,
        HEADS / SUB_H,
        DT / SUB_W,
        0,
        units,
        1,
        0,
        0,
        0,
        HEADS * DT,
        SK * DT,
        SK * DT,
        HEADS * SK,
        HEADS * DT,
        CB_Q,
        CB_K,
        CB_V,
        CB_MASK,
        CB_COL_IDENTITY,
        CB_OUT_A,
        CB_OUT_B,
        CB_MAX_A,
        CB_MAX_B,
        CB_SUM_A,
        CB_SUM_B,
        CB_EXP_DIFF,
        CB_OUT);
}

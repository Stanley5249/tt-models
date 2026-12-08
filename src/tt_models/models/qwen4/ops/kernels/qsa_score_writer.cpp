// QSA decode scores, writer: each summed block tile of this core to tile column lane * WB + i of the scores.
// compile-time args: [LANES, PER_LANE, POS_BYTES, NCORES, WB] + accessors (pos, sums)
// runtime args: [pos, sums, j]
#include "api/dataflow/dataflow_api.h"
#include "qsa_score.hpp"

constexpr uint32_t LANES = get_compile_time_arg_val(0);
constexpr uint32_t PER_LANE = get_compile_time_arg_val(1);
constexpr uint32_t POS_BYTES = get_compile_time_arg_val(2);
constexpr uint32_t NCORES = get_compile_time_arg_val(3);
constexpr uint32_t WB = get_compile_time_arg_val(4);  // blocks (tile columns) per lane
constexpr auto pos_args = TensorAccessorArgs<5>();
constexpr auto sums_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t pos_addr = get_arg_val<uint32_t>(0);
    const uint32_t sums_addr = get_arg_val<uint32_t>(1);
    const uint32_t j = get_arg_val<uint32_t>(2);
    const auto pos = TensorAccessor(pos_args, pos_addr, POS_BYTES);
    const auto sums = TensorAccessor(sums_args, sums_addr, qsa_score::F32_TILE);
    const uint32_t scratch = get_write_ptr(qsa_score::CB_WPOS);
    noc_async_read(pos.get_noc_addr(0), scratch, POS_BYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scratch);
    for (uint32_t b = 0; b < LANES; ++b) {
        const uint32_t nb = qsa_score::lane_blocks<PER_LANE>(p, b);
        for (uint32_t i = j; i < nb; i += NCORES) {
            cb_wait_front(qsa_score::CB_OUT, 1);
            noc_async_write(get_read_ptr(qsa_score::CB_OUT), sums.get_noc_addr(b * WB + i), qsa_score::F32_TILE);
            noc_async_write_barrier();
            cb_pop_front(qsa_score::CB_OUT, 1);
        }
    }
}

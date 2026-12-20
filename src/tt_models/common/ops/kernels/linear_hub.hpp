// Multicast the input of a streamed linear projection to every worker.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "hub_input.hpp"
#include "linear_common.hpp"
#include "multicast.hpp"

constexpr MulticastGrid GRID = {
    get_compile_time_arg_val(NEXT_CT),
    get_compile_time_arg_val(NEXT_CT + 1),
    get_compile_time_arg_val(NEXT_CT + 2),
    get_compile_time_arg_val(NEXT_CT + 3),
    get_compile_time_arg_val(NEXT_CT + 4)};

template <typename Args>
FORCE_INLINE uint32_t multicast_input(const Args& x_args) {
    const uint32_t sem = get_semaphore(SEM_X);
#ifdef X_SEM
    // Other cores of this program compute the inputs.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(X_SEM)), X_COUNT);
#endif
    for (uint32_t i = 0; i < INPUTS; ++i) {
        const uint32_t x = get_write_ptr(CB_X) + i * K_T * BF16_TILE;
        const uint32_t src = local_input<BF16_TILE>(x_args, get_arg_val<uint32_t>(i), x, K_T);
        // the signal is the number of inputs that have arrived
        multicast_block(GRID, src, x, K_T * BF16_TILE, sem, i + 1);
    }
    noc_async_write_barrier();
    return sem;
}

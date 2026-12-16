// Multicast the input of a streamed linear projection to every worker.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "hub_input.hpp"
#include "linear_common.hpp"

constexpr uint32_t X0 = get_compile_time_arg_val(NEXT_CT);
constexpr uint32_t Y0 = get_compile_time_arg_val(NEXT_CT + 1);
constexpr uint32_t X1 = get_compile_time_arg_val(NEXT_CT + 2);
constexpr uint32_t Y1 = get_compile_time_arg_val(NEXT_CT + 3);
constexpr uint32_t DESTS = get_compile_time_arg_val(NEXT_CT + 4);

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
        noc_async_write_multicast(src, get_noc_multicast_addr(X0, Y0, X1, Y1, x), K_T * BF16_TILE, DESTS);
        // the number of inputs that have arrived
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = i + 1;
        noc_semaphore_set_multicast(sem, get_noc_multicast_addr(X0, Y0, X1, Y1, sem), DESTS);
        noc_async_write_barrier();
    }
    return sem;
}

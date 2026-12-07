// Reducer: collects the workers' sums and partial products, then multicasts its result.
#include "api/dataflow/dataflow_api.h"
#include "hyper.hpp"

constexpr uint32_t X0 = get_compile_time_arg_val(NEXT_CT);
constexpr uint32_t Y0 = get_compile_time_arg_val(NEXT_CT + 1);
constexpr uint32_t X1 = get_compile_time_arg_val(NEXT_CT + 2);
constexpr uint32_t Y1 = get_compile_time_arg_val(NEXT_CT + 3);
constexpr uint32_t DESTS = get_compile_time_arg_val(NEXT_CT + 4);
constexpr auto wo_args = TensorAccessorArgs<NEXT_CT + 5>();

void kernel_main() {
    const uint32_t c = get_arg_val<uint32_t>(0);
    const uint32_t wo_addr = get_arg_val<uint32_t>(1);

    // ones in column 0 sum a row by matmul; selector s moves column s to column 0
    cb_reserve_back(CB_CONST, S + 1);
    const uint32_t consts = get_write_ptr(CB_CONST);
    zero_full_tile(consts);
    for (uint32_t r = 0; r < 32; ++r) {
        set_full_one(consts, r, 0);
    }
    for (uint32_t s = 0; s < S; ++s) {
        const uint32_t t = consts + (1 + s) * FULL_BF16_TILE;
        zero_full_tile(t);
        set_full_one(t, s, 0);
    }
    cb_push_back(CB_CONST, S + 1);

    cb_reserve_back(CB_RIN, W * RIN_T);
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_RIN));
    noc_semaphore_wait(arrived, W);
    cb_push_back(CB_RIN, W * RIN_T);

    if (c == 0) {
        cb_wait_front(CB_RINV, S);
        const uint32_t dst = get_write_ptr(CB_INV);  // the same address on every core
        noc_async_write_multicast(get_read_ptr(CB_RINV), get_noc_multicast_addr(X0, Y0, X1, Y1, dst), S * F32_TILE, DESTS);
        noc_async_write_barrier();
        const uint32_t sem = get_semaphore(SEM_INV);
        noc_semaphore_inc_multicast(get_noc_multicast_addr(X0, Y0, X1, Y1, sem), 1, DESTS);
    }
    if (c < LOW_T) {
        cb_wait_front(CB_ROUT, 1);
        const uint32_t dst = get_write_ptr(CB_LOW) + c * BF16_TILE;
        noc_async_write_multicast(get_read_ptr(CB_ROUT), get_noc_multicast_addr(X0, Y0, X1, Y1, dst), BF16_TILE, DESTS);
        noc_async_write_barrier();
        const uint32_t sem = get_semaphore(SEM_LOW);
        noc_semaphore_inc_multicast(get_noc_multicast_addr(X0, Y0, X1, Y1, sem), 1, DESTS);
        cb_pop_front(CB_ROUT, 1);
    } else {
        const auto wo = TensorAccessor(wo_args, wo_addr, BF16_TILE);
        cb_wait_front(CB_ROUT, S);
        uint32_t p = get_read_ptr(CB_ROUT);
        for (uint32_t s = 0; s < S; ++s, p += BF16_TILE) {
            noc_async_write(p, wo.get_noc_addr(s), BF16_TILE);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_ROUT, S);
    }
    noc_async_atomic_barrier();
}

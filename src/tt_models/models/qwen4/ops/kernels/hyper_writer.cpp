// Worker: writes the injected residual, sends sums and partial products to the reducers, hands the
// multicast inverse and low-rank tiles to compute, and writes the mixed columns.
#include "api/dataflow/dataflow_api.h"
#include "hyper.hpp"

constexpr auto xo_args = TensorAccessorArgs<NEXT_CT>();
constexpr auto mix_args = TensorAccessorArgs<xo_args.next_compile_time_args_offset()>();
constexpr uint32_t H_T = get_compile_time_arg_val(mix_args.next_compile_time_args_offset());

void kernel_main() {
    const uint32_t xo_addr = get_arg_val<uint32_t>(0);
    const uint32_t mix_addr = get_arg_val<uint32_t>(1);
    const uint32_t q = get_arg_val<uint32_t>(2);
    // then (x, y) of every reducer

    if constexpr (INJECT) {
        const auto xo = TensorAccessor(xo_args, xo_addr, BF16_TILE);
        cb_wait_front(CB_XN, K_T);
        uint32_t p = get_read_ptr(CB_XN);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t j = 0; j < NCOL; ++j, p += BF16_TILE) {
                noc_async_write(p, xo.get_noc_addr(s * H_T + q * NCOL + j), BF16_TILE);
            }
        }
    }

    // sums of squares to every reducer, then u[c, :] to reducer c
    const uint32_t rin = get_write_ptr(CB_RIN);  // the same address on every core
    const uint32_t slot = rin + q * RIN_T * F32_TILE;
    cb_wait_front(CB_SQ, S);
    cb_wait_front(CB_U, WD_COLS * S);
    const uint32_t sq = get_read_ptr(CB_SQ);
    const uint32_t u = get_read_ptr(CB_U);
    for (uint32_t c = 0; c < REDUCERS; ++c) {
        const uint32_t rx = get_arg_val<uint32_t>(3 + 2 * c);
        const uint32_t ry = get_arg_val<uint32_t>(4 + 2 * c);
        noc_async_write(sq, get_noc_addr(rx, ry, slot), S * F32_TILE);
        noc_async_write(u + c * S * F32_TILE, get_noc_addr(rx, ry, slot + S * F32_TILE), S * F32_TILE);
    }
    noc_async_write_barrier();
    const uint32_t sem_rin = get_semaphore(SEM_RIN);
    for (uint32_t c = 0; c < REDUCERS; ++c) {
        const uint32_t rx = get_arg_val<uint32_t>(3 + 2 * c);
        const uint32_t ry = get_arg_val<uint32_t>(4 + 2 * c);
        noc_semaphore_inc(get_noc_addr(rx, ry, sem_rin), 1);
    }
    cb_pop_front(CB_SQ, S);
    cb_pop_front(CB_U, WD_COLS * S);

    // inverse RMS and low-rank tiles, multicast by the reducers
    cb_reserve_back(CB_INV, S);
    cb_reserve_back(CB_LOW, LOW_T);
    volatile tt_l1_ptr uint32_t* inv_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_INV));
    noc_semaphore_wait(inv_ready, 1);
    cb_push_back(CB_INV, S);
    volatile tt_l1_ptr uint32_t* low_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LOW));
    noc_semaphore_wait(low_ready, LOW_T);
    cb_push_back(CB_LOW, LOW_T);

    const auto mix = TensorAccessor(mix_args, mix_addr, BF16_TILE);
    cb_wait_front(CB_MIX, NCOL);
    uint32_t p = get_read_ptr(CB_MIX);
    for (uint32_t j = 0; j < NCOL; ++j, p += BF16_TILE) {
        noc_async_write(p, mix.get_noc_addr(q * NCOL + j), BF16_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(CB_MIX, NCOL);
    noc_async_atomic_barrier();
}

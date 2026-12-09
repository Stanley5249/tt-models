// Worker: writes the injected residual, sends its rows of the sums and partial products to the
// reducers, hands the multicast inverse norms and low-rank tiles to compute, and writes the mixed columns.
#include "api/dataflow/dataflow_api.h"
#include "hyper.hpp"

constexpr auto xo_args = TensorAccessorArgs<NEXT_CT>();
constexpr auto mix_args = TensorAccessorArgs<xo_args.next_compile_time_args_offset()>();
constexpr uint32_t H_T = get_compile_time_arg_val(mix_args.next_compile_time_args_offset());

void kernel_main() {
    const uint32_t xo_addr = get_arg_val<uint32_t>(0);
    const uint32_t mix_addr = get_arg_val<uint32_t>(1);
    const uint32_t q = get_arg_val<uint32_t>(2);
    const uint32_t rx = get_arg_val<uint32_t>(3);  // the reducer
    const uint32_t ry = get_arg_val<uint32_t>(4);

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

    const uint64_t sem_rin = get_noc_addr(rx, ry, get_semaphore(SEM_RIN));
    // sums of squares to the reducer (buffers have the same address on every core)
    cb_wait_front(CB_SUM, 1);
    write_stacked(get_read_ptr(CB_SUM), rx, ry, get_write_ptr(CB_RIN), q);
    noc_async_write_barrier();
    noc_semaphore_inc(sem_rin, 1);

    // the inverse norms, multicast by the sum reducer
    cb_reserve_back(CB_INV, S);
    volatile tt_l1_ptr uint32_t* inv_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_INV));
    noc_semaphore_wait(inv_ready, 1);
    cb_push_back(CB_INV, S);
    cb_pop_front(CB_SUM, 1);

    // u to the reducer
    cb_wait_front(CB_U, WD_COLS);
    for (uint32_t c = 0; c < WD_COLS; ++c) {
        write_stacked(get_read_ptr(CB_U) + c * F32_TILE, rx, ry, get_write_ptr(CB_RU) + c * STACK_T * 4096, q);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(sem_rin, 1);

    // low-rank tiles, multicast by the reducers
    cb_reserve_back(CB_LOW, LOW_T);
    volatile tt_l1_ptr uint32_t* low_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LOW));
    noc_semaphore_wait(low_ready, 1);
    cb_push_back(CB_LOW, LOW_T);

    const auto mix = TensorAccessor(mix_args, mix_addr, BF16_TILE);
    cb_wait_front(CB_MIX, NCOL);
    uint32_t p = get_read_ptr(CB_MIX);
    for (uint32_t j = 0; j < NCOL; ++j, p += BF16_TILE) {
        noc_async_write(p, mix.get_noc_addr(q * NCOL + j), BF16_TILE);
    }
#ifdef SIGNAL
    // the router of this program: with ROUTER_X, this worker's columns of its input go to the router's
    // CB ROUTER_X, at the same address on every core; then each of its cores counts this worker
    const uint32_t n_router = get_arg_val<uint32_t>(5);
#ifdef ROUTER_X
    const uint32_t router_x = get_write_ptr(ROUTER_X) + q * NCOL * BF16_TILE;
    for (uint32_t i = 0; i < n_router; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(6 + 2 * i), y = get_arg_val<uint32_t>(7 + 2 * i);
        noc_async_write(get_read_ptr(CB_MIX), get_noc_addr(x, y, router_x), NCOL * BF16_TILE);
    }
#endif
    noc_async_write_barrier();
    for (uint32_t i = 0; i < n_router; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(6 + 2 * i), y = get_arg_val<uint32_t>(7 + 2 * i);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(SIGNAL)), 1);
    }
#else
    noc_async_write_barrier();
#endif
    cb_pop_front(CB_MIX, NCOL);
    cb_pop_front(CB_U, WD_COLS);
    noc_async_atomic_barrier();
}

// Hub: multicasts x, then gathers each batch's intermediates and multicasts them.
#include "api/dataflow/dataflow_api.h"
#include "ff_common.hpp"
#include "hub_input.hpp"
#include "tail.hpp"

constexpr uint32_t X0 = get_compile_time_arg_val(NEXT_CT);
constexpr uint32_t Y0 = get_compile_time_arg_val(NEXT_CT + 1);
constexpr uint32_t X1 = get_compile_time_arg_val(NEXT_CT + 2);
constexpr uint32_t Y1 = get_compile_time_arg_val(NEXT_CT + 3);
constexpr uint32_t DESTS = get_compile_time_arg_val(NEXT_CT + 4);
constexpr auto x_args = TensorAccessorArgs<NEXT_CT + 5>();
constexpr auto r_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

FORCE_INLINE void signal_grid(uint32_t sem_id, uint32_t value) {
    const uint32_t sem = get_semaphore(sem_id);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = value;
    noc_semaphore_set_multicast(sem, get_noc_multicast_addr(X0, Y0, X1, Y1, sem), DESTS);
}

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t route_addr = get_arg_val<uint32_t>(1);
    const auto s_r = TensorAccessor(r_args, route_addr, 2 * E);

    const uint32_t x = get_write_ptr(CB_X);
    const uint32_t src = local_input<TB>(x_args, x_addr, x, ROWS * H_T);
    noc_async_write_multicast(src, get_noc_multicast_addr(X0, Y0, X1, Y1, x), ROWS * H_T * TB, DESTS);
    signal_grid(SEM_X, 1);

    volatile tt_l1_ptr uint16_t* route = read_routing(s_r, get_arg_val<uint32_t>(2));
    ExpertId list[E];
    const uint32_t n = selected_experts(route, list);
    volatile tt_l1_ptr uint32_t* cnt =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_CNT));
    volatile tt_l1_ptr uint32_t* ack =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ACK));
    const uint32_t hm = get_write_ptr(CB_HM);
    uint32_t batches = 0, units = 0;
    for (uint32_t b = 0; b < n; b += BATCH) {
        const uint32_t k = (n - b < BATCH ? n - b : BATCH) * I_T;
        units += k;
        {        noc_semaphore_wait_min(cnt, units);}
        noc_semaphore_wait_min(ack, batches * STRIDE);  // nobody reads the previous batch any more
        noc_async_write_multicast(hm, get_noc_multicast_addr(X0, Y0, X1, Y1, hm), ROWS * k * TB, DESTS);
        signal_grid(SEM_H, ++batches);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    noc_semaphore_wait_min(ack, batches * STRIDE);
    serve_norm_rounds(DOWN_WORKERS, X0, Y0, X1, Y1, DESTS);
    *cnt = 0;
    *ack = 0;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X)) = 0;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_H)) = 0;
}

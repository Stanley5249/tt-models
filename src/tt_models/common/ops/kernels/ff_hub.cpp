// Hub: multicasts x, then gathers each batch's intermediates and multicasts them.
#include "api/dataflow/dataflow_api.h"
#include "ff_common.hpp"
#include "hub_input.hpp"
#include "multicast.hpp"
#include "tail.hpp"

constexpr MulticastGrid GRID = {
    get_compile_time_arg_val(NEXT_CT),
    get_compile_time_arg_val(NEXT_CT + 1),
    get_compile_time_arg_val(NEXT_CT + 2),
    get_compile_time_arg_val(NEXT_CT + 3),
    get_compile_time_arg_val(NEXT_CT + 4)};
constexpr auto x_args = TensorAccessorArgs<NEXT_CT + 5>();
constexpr auto r_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t route_addr = get_arg_val<uint32_t>(1);
    const auto s_r = TensorAccessor(r_args, route_addr, 2 * E);

    const uint32_t x = get_write_ptr(CB_X);
    const uint32_t src = local_input<TB>(x_args, x_addr, x, H_T);
    multicast_block(GRID, src, x, H_T * TB, get_semaphore(SEM_X), 1);

    volatile tt_l1_ptr uint16_t* route = read_routing(s_r);
    ExpertId list[E];
    const uint32_t n = selected_experts(route, list);
    volatile tt_l1_ptr uint32_t* ack =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ACK));
    const uint32_t hm = get_write_ptr(CB_HM);
    const auto count = [](uint32_t slot) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_count(slot)));
    };
    uint32_t batches = 0;
    uint32_t units[SLOTS] = {};
    for (uint32_t b = 0; b < n; b += BATCH) {
        const uint32_t k = (n - b < BATCH ? n - b : BATCH) * I_T;
        const uint32_t slot = batches % SLOTS;
        const uint32_t at = hm + slot * BATCH * I_T * TB;
        units[slot] += k;
        noc_semaphore_wait_min(count(slot), units[slot]);
        if (batches >= SLOTS) {  // nobody reads the batch that had this slot any more
            noc_semaphore_wait_min(ack, (batches - SLOTS + 1) * DOWN_WORKERS);
        }
        multicast_block(GRID, at, at, k * TB, get_semaphore(SEM_H), ++batches);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    noc_semaphore_wait_min(ack, batches * DOWN_WORKERS);
    serve_norm_rounds(DOWN_WORKERS, GRID);
    for (uint32_t slot = 0; slot < SLOTS; ++slot) {
        *count(slot) = 0;
    }
    *ack = 0;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X)) = 0;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_H)) = 0;
}

// Worker: hands the multicast x and h batches to the compute kernel, sends this
// worker's intermediates to the hub, and writes the output columns.
#include "api/dataflow/dataflow_api.h"
#include "exchange.hpp"
#include "ff_common.hpp"
#include "tail.hpp"

constexpr auto out_args = TensorAccessorArgs<NEXT_CT>();
constexpr uint32_t TAIL_CT = out_args.next_compile_time_args_offset();

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t w = get_arg_val<uint32_t>(2);
    const uint32_t q = get_arg_val<uint32_t>(3);
    volatile tt_l1_ptr uint32_t* x_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X));
    volatile tt_l1_ptr uint32_t* h_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_H));
    const uint32_t hm = get_write_ptr(CB_HM);  // the same address on every core
    const uint64_t hub_ack = get_noc_addr(HUB_X, HUB_Y, get_semaphore(SEM_ACK));

#if TAIL > 0
    const TailWriter<TAIL_CT> tail{4, q, DC};
    if (q < DOWN_WORKERS) {
        tail.load();
    }
#endif
    cb_reserve_back(CB_X, H_T);
    noc_semaphore_wait(x_ready, 1);
    cb_push_back(CB_X, H_T);

    cb_wait_front(CB_LIST, 1);
    volatile tt_l1_ptr ExpertId* list = reinterpret_cast<volatile tt_l1_ptr ExpertId*>(get_read_ptr(CB_LIST));
    const uint32_t n = list[0];
    list += 1;
    uint32_t seen = 0, batches = 0;
    for (uint32_t b = 0; b < n; b += BATCH) {
        const uint32_t nb = n - b < BATCH ? n - b : BATCH;
        const uint32_t slot = batches % SLOTS;
        const uint32_t at = hm + slot * BATCH * I_T * TB;
        const uint64_t hub_count = get_noc_addr(HUB_X, HUB_Y, get_semaphore(sem_count(slot)));
        if (batches >= SLOTS) {  // the hub has sent the batch that had this slot
            noc_semaphore_wait_min(h_ready, batches - SLOTS + 1);
        }
        for (uint32_t i = 0; i < nb; ++i) {
            for_my_units(list[b + i], bank, w, seen, [&](uint32_t c, uint32_t) {
                cb_wait_front(CB_H, 1);
                noc_async_write(get_read_ptr(CB_H), get_noc_addr(HUB_X, HUB_Y, at + (i * I_T + c) * TB), TB);
                noc_async_write_barrier();  // the data is in place before it is counted
                noc_semaphore_inc(hub_count, 1);
                cb_pop_front(CB_H, 1);
            });
        }
        if (q < DOWN_WORKERS) {
            cb_reserve_back(CB_HM, BATCH * I_T);
            if (batches >= SLOTS) {  // the compute kernel is done with the batch that had this slot
                noc_semaphore_inc(hub_ack, 1);
            }
            noc_semaphore_wait_min(h_ready, batches + 1);
            cb_push_back(CB_HM, BATCH * I_T);
        }
        ++batches;
    }
    if (q < DOWN_WORKERS) {
        cb_reserve_back(CB_HM, SLOTS * BATCH * I_T);
        noc_semaphore_inc(hub_ack, batches < SLOTS ? batches : SLOTS);
    } else {
        noc_semaphore_wait_min(h_ready, batches);
    }
    noc_semaphore_set(x_ready, 0);
    noc_semaphore_set(h_ready, 0);
    if (q < DOWN_WORKERS) {
        exchange_partials(q, DC, GATE_X, GATE_Y);
#if TAIL > 0
        tail.run(HUB_X, HUB_Y, CB_OUT);
#else
        const auto s_out = TensorAccessor(out_args, out_addr, TB);
        cb_wait_front(CB_OUT, DC);
        uint32_t p = get_read_ptr(CB_OUT);
        for (uint32_t c = 0; c < DC; ++c, p += TB) {
            noc_async_write(p, s_out.get_noc_addr(q * DC + c), TB);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, DC);
#endif
    }
    noc_async_atomic_barrier();
}

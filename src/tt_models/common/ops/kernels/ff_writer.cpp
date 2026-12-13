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
    const uint64_t hub_cnt = get_noc_addr(HUB_X, HUB_Y, get_semaphore(SEM_CNT));
    const uint64_t hub_ack = get_noc_addr(HUB_X, HUB_Y, get_semaphore(SEM_ACK));

#if TAIL > 0
    const TailWriter<TAIL_CT> tail{4, q, DC};
    if (q < DOWN_WORKERS) {
        tail.load();
    }
#endif
    cb_reserve_back(CB_X, ROWS * H_T);
    noc_semaphore_wait(x_ready, 1);
    cb_push_back(CB_X, ROWS * H_T);

    cb_wait_front(CB_LIST, 1);
    volatile tt_l1_ptr ExpertId* list = reinterpret_cast<volatile tt_l1_ptr ExpertId*>(get_read_ptr(CB_LIST));
    const uint32_t n = list[0];
    list += 1;
    uint32_t seen = 0, batches = 0;
    for (uint32_t b = 0; b < n; b += BATCH) {
        const uint32_t nb = n - b < BATCH ? n - b : BATCH;
        const uint32_t k = nb * I_T;
        for (uint32_t i = 0; i < nb; ++i) {
            for_my_units(list[b + i], bank, w, seen, [&](uint32_t c, uint32_t) {
                cb_wait_front(CB_H, ROWS);
                const uint32_t src = get_read_ptr(CB_H);
                for (uint32_t r = 0; r < ROWS; ++r) {
                    noc_async_write(
                        src + r * TB, get_noc_addr(HUB_X, HUB_Y, hm + (r * k + i * I_T + c) * TB), TB);
                }
                noc_async_write_barrier();  // the data is in place before it is counted
                noc_semaphore_inc(hub_cnt, 1);
                cb_pop_front(CB_H, ROWS);
            });
        }
        ++batches;
        if (q < DOWN_WORKERS) {
            cb_reserve_back(CB_HM, ROWS * BATCH * I_T);
            {            noc_semaphore_wait_min(h_ready, batches);}
            cb_push_back(CB_HM, ROWS * BATCH * I_T);
            cb_reserve_back(CB_HM, ROWS * BATCH * I_T);  // the compute kernel is done with this batch
        } else {
            noc_semaphore_wait_min(h_ready, batches);
        }
        noc_semaphore_inc(hub_ack, 1);
    }
    noc_semaphore_set(x_ready, 0);
    noc_semaphore_set(h_ready, 0);
    if (q < DOWN_WORKERS) {
        if constexpr (EXCHANGE) {
            exchange_partials(q, DC, GATE_X, GATE_Y);
        }
#if TAIL > 0
        tail.run(HUB_X, HUB_Y, CB_OUT);
#else
        const auto s_out = TensorAccessor(out_args, out_addr, TB);
        cb_wait_front(CB_OUT, ROWS * DC);
        uint32_t p = get_read_ptr(CB_OUT);
        for (uint32_t r = 0; r < ROWS; ++r) {
            for (uint32_t c = 0; c < DC; ++c, p += TB) {
                noc_async_write(p, s_out.get_noc_addr(r * H_T + q * DC + c), TB);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, ROWS * DC);
#endif
    }
    noc_async_atomic_barrier();
}

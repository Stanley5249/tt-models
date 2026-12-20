// Worker: waits for the signal of each round, writes 1 KiB to the hub and answers.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t rounds = get_arg_val<uint32_t>(0), q = get_arg_val<uint32_t>(1);
    const uint32_t hub_x = get_arg_val<uint32_t>(2), hub_y = get_arg_val<uint32_t>(3);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    const uint32_t from = get_write_ptr(1);
    for (uint32_t r = 1; r <= rounds; ++r) {
        noc_semaphore_wait_min(ready, r);
        noc_async_write(from, get_noc_addr(hub_x, hub_y, from + q * 1024), 1024);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
    *ready = 0;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)) = 1;  // stops the reader of this core
}

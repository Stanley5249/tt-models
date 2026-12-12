// Gateway: hands the partials that arrive from the other chip to the workers.
#include "api/dataflow/dataflow_api.h"
#include "exchange.hpp"

constexpr uint32_t WORKERS = get_compile_time_arg_val(0);
constexpr uint32_t BYTES = get_compile_time_arg_val(1);
constexpr uint32_t PACKET = get_compile_time_arg_val(2);

void kernel_main() {
    const uint32_t count_addr = get_arg_val<uint32_t>(0);
    constexpr uint32_t packets = (BYTES + PACKET - 1) / PACKET;
    constexpr uint32_t chunk = BYTES / WORKERS;
    volatile tt_l1_ptr uint32_t* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(count_addr);
    noc_semaphore_wait(count, packets);
    noc_semaphore_set(count, 0);
    const uint32_t rx = get_write_ptr(CB_RX), remote = get_write_ptr(CB_REMOTE);
    for (uint32_t q = 0; q < WORKERS; ++q) {
        noc_async_write(
            rx + q * chunk, get_noc_addr(get_arg_val<uint32_t>(1 + 2 * q), get_arg_val<uint32_t>(2 + 2 * q), remote), chunk);
    }
    noc_async_write_barrier();
    const uint32_t sem = get_semaphore(SEM_REMOTE);
    for (uint32_t q = 0; q < WORKERS; ++q) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(1 + 2 * q), get_arg_val<uint32_t>(2 + 2 * q), sem), 1);
    }
    noc_async_atomic_barrier();
}

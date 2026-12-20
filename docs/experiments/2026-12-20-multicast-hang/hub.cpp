// Hub of the stress program: every round multicasts a block and its signal, reads from L1 of other cores as the
// hub of the experts does, and waits until all workers have answered.
#include "api/dataflow/dataflow_api.h"
#include "../../../src/tt_models/common/ops/kernels/multicast.hpp"
#include "reads.hpp"

constexpr MulticastGrid GRID = {
    get_compile_time_arg_val(0),
    get_compile_time_arg_val(1),
    get_compile_time_arg_val(2),
    get_compile_time_arg_val(3),
    get_compile_time_arg_val(4)};
constexpr uint32_t BYTES = get_compile_time_arg_val(5);
constexpr uint32_t WORKERS = get_compile_time_arg_val(6);

// The same transfer without the wait of `multicast_block`. Unless `linked`, every packet reserves a path.
FORCE_INLINE void send(uint32_t x, uint32_t sem, uint32_t value, bool linked) {
    noc_async_write_multicast(
        x, get_noc_multicast_addr(GRID.x0, GRID.y0, GRID.x1, GRID.y1, x), BYTES, GRID.dests, linked);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = value;
    noc_semaphore_set_multicast(sem, get_noc_multicast_addr(GRID.x0, GRID.y0, GRID.x1, GRID.y1, sem), GRID.dests);
}

void kernel_main() {
    const uint32_t rounds = get_arg_val<uint32_t>(0);
    const uint32_t x = get_write_ptr(0), sem = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* answers = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    for (uint32_t r = 1; r <= rounds; ++r) {
#if defined(PACKETS)
        send(x, sem, r, false);
#elif defined(UNWAITED)
        send(x, sem, r - 1, true);
        send(x, sem, r, true);
#else
        multicast_block(GRID, x, x, BYTES, sem, r - 1);
        multicast_block(GRID, x, x, BYTES, sem, r);
#endif
        read_rows(get_write_ptr(2));
        noc_semaphore_wait_min(answers, r * WORKERS);
#if !defined(SHARED)
        noc_async_write_barrier();
#endif
    }
    noc_async_write_barrier();
    *answers = 0;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = 0;
}

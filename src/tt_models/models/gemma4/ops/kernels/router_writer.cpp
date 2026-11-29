// Router matmul core: sends its logits tile to every top-k core.
#include "api/dataflow/dataflow_api.h"
#include "rows.hpp"

constexpr uint32_t CB_LOGIT = get_compile_time_arg_val(0);
constexpr uint32_t CB_LOGITS = get_compile_time_arg_val(1);
constexpr uint32_t SEM = get_compile_time_arg_val(2);

void kernel_main() {
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t dst = get_write_ptr(CB_LOGITS) + col * F32_TILE;  // the same address on every core
    const uint32_t sem = get_semaphore(SEM);
    cb_wait_front(CB_LOGIT, 1);
    const uint32_t src = get_read_ptr(CB_LOGIT);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(2 + 2 * i), y = get_arg_val<uint32_t>(3 + 2 * i);
        noc_async_write(src, get_noc_addr(x, y, dst), F32_TILE);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(2 + 2 * i), y = get_arg_val<uint32_t>(3 + 2 * i);
        noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
    }
    noc_async_atomic_barrier();
    cb_pop_front(CB_LOGIT, 1);
}

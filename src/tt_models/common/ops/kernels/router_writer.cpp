// Router matmul core: sends its logits tile to every top-k core, and with BIAS the tile of sigmoids COLS tiles later. With CANDIDATES it also ranks the
// tile's rows below TOP_HALF and sends each row's list to its top-k core (see router_rank.hpp).
#include "api/dataflow/dataflow_api.h"
#include "rows.hpp"
#ifdef CANDIDATES
#include "router_rank.hpp"
#endif

constexpr uint32_t CB_LOGIT = get_compile_time_arg_val(0);
constexpr uint32_t CB_LOGITS = get_compile_time_arg_val(1);
constexpr uint32_t SEM = get_compile_time_arg_val(2);

void kernel_main() {
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t dst = get_write_ptr(CB_LOGITS) + col * F32_TILE;  // the same address on every core
    const uint32_t sem = get_semaphore(SEM);
#ifdef BIAS
    constexpr uint32_t OUTS = 2;
#else
    constexpr uint32_t OUTS = 1;
#endif
    cb_wait_front(CB_LOGIT, OUTS);
    const uint32_t src = get_read_ptr(CB_LOGIT);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(2 + 2 * i), y = get_arg_val<uint32_t>(3 + 2 * i);
        noc_async_write(src, get_noc_addr(x, y, dst), F32_TILE);
#ifdef BIAS
        noc_async_write(src + F32_TILE, get_noc_addr(x, y, dst + BIAS_COLS * F32_TILE), F32_TILE);
#endif
    }
#ifdef CANDIDATES
    send_lists<TOP_K, TOP_COLS, TOP_RANKED>(src, get_write_ptr(CANDIDATES), col, 0, TOP_HALF, TOP_PER, 2);
#endif
    noc_async_write_barrier();
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(2 + 2 * i), y = get_arg_val<uint32_t>(3 + 2 * i);
        noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
    }
    noc_async_atomic_barrier();
    cb_pop_front(CB_LOGIT, OUTS);
}

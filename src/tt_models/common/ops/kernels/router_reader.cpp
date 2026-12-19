// Router matmul core: reads the router input and one column of the router weights, PARTS shards that
// lie in different DRAM banks. With X_SEM the input comes from other cores of the same program: the
// weights stream while the reader waits for X_COUNT increments of semaphore X_SEM, and with
// X_PUSHED those cores wrote x into CB_X themselves. With CANDIDATES the reader then ranks the rows
// of the logits tile from TOP_HALF on (see router_rank.hpp).
#include "api/dataflow/dataflow_api.h"
#include "rows.hpp"
#ifdef CANDIDATES
#include "router_rank.hpp"
#endif

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_W = get_compile_time_arg_val(1);
constexpr uint32_t K_T = get_compile_time_arg_val(2);
constexpr uint32_t COLS = get_compile_time_arg_val(3);
constexpr uint32_t PARTS = get_compile_time_arg_val(4);
constexpr uint32_t BANKS = get_compile_time_arg_val(5);
constexpr auto x_args = TensorAccessorArgs<6>();
constexpr uint32_t W_TILE = 2048;

void kernel_main() {
    const auto s_x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), BF16_TILE);
    const uint32_t weight = get_arg_val<uint32_t>(1);
    const uint32_t col = get_arg_val<uint32_t>(2);
    cb_reserve_back(CB_X, K_T);
    cb_reserve_back(CB_W, K_T);
    uint32_t x = get_write_ptr(CB_X), w = get_write_ptr(CB_W);
    constexpr uint32_t bytes = K_T / PARTS * W_TILE;
    for (uint32_t p = 0; p < PARTS; ++p, w += bytes) {
        const uint32_t shard = col * PARTS + p;
        noc_async_read(get_noc_addr_from_bank_id<true>(shard % BANKS, weight + shard / BANKS * bytes), w, bytes);
    }
#ifdef X_SEM
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(X_SEM));
    noc_semaphore_wait(ready, X_COUNT);
    noc_semaphore_set(ready, 0);
#endif
#ifndef X_PUSHED
    for (uint32_t k = 0; k < K_T; ++k, x += BF16_TILE) {
        noc_async_read(s_x.get_noc_addr(k), x, BF16_TILE);
    }
#endif
#ifdef BIAS
    // the first row of a whole tile, to every row
    const auto s_b = TensorAccessor(
        TensorAccessorArgs<x_args.next_compile_time_args_offset()>(), get_arg_val<uint32_t>(3), 4096);
    cb_reserve_back(BIAS, 1);
    for (uint32_t side = 0; side < 2; ++side) {
        const uint64_t from = s_b.get_noc_addr(col, side * 1024);
        for (uint32_t row = 0; row < TILE_H; ++row) {
            noc_async_read(from, get_write_ptr(BIAS) + face_row(row, side, 4), 64);
        }
    }
#endif
    noc_async_read_barrier();
#ifdef BIAS
    cb_push_back(BIAS, 1);
#endif
    cb_push_back(CB_X, K_T);
    cb_push_back(CB_W, K_T);
#ifdef CANDIDATES
    // runtime args 3..: the top-k cores, as their count and NoC (x, y)
    const uint32_t n = get_arg_val<uint32_t>(3);
    cb_wait_front(LOGIT_CB, 1);  // the writer pops it, once it sent its own lists
    send_lists<TOP_K, TOP_COLS, TOP_RANKED>(
        get_read_ptr(LOGIT_CB), get_write_ptr(CANDIDATES), col, TOP_HALF, TILE_H, TOP_PER, 4);
    noc_async_write_barrier();
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t cx = get_arg_val<uint32_t>(4 + 2 * i), cy = get_arg_val<uint32_t>(5 + 2 * i);
        noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(TOP_SEM)), 1);
    }
    noc_async_atomic_barrier();
#endif
}

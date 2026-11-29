// Router matmul core: reads the router input and one column of the router weights, PARTS shards that
// lie in different DRAM banks.
#include "api/dataflow/dataflow_api.h"
#include "rows.hpp"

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
    for (uint32_t k = 0; k < K_T; ++k, x += BF16_TILE) {
        noc_async_read(s_x.get_noc_addr(k), x, BF16_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X, K_T);
    cb_push_back(CB_W, K_T);
}

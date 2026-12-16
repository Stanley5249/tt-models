// Guesser (ops/guess.py): reads its column of the weights of each layer ahead of time and waits for the layer's input,
// which the hub of the attention's first program writes to CB_X.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_W = get_compile_time_arg_val(1);
constexpr uint32_t K_T = get_compile_time_arg_val(2);
constexpr uint32_t PARTS = get_compile_time_arg_val(3);
constexpr uint32_t BANKS = get_compile_time_arg_val(4);
constexpr uint32_t BYTES = K_T / PARTS * 2048;

void kernel_main() {
    const uint32_t col = get_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* inputs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(1));
    for (uint32_t layer = 0; layer < LAYERS; ++layer) {
        const uint32_t weight = get_arg_val<uint32_t>(2 + layer);
        cb_reserve_back(CB_W, K_T);
        uint32_t w = get_write_ptr(CB_W);
        for (uint32_t shard = col * PARTS; shard < (col + 1) * PARTS; ++shard, w += BYTES) {
            noc_async_read(get_noc_addr_from_bank_id<true>(shard % BANKS, weight + shard / BANKS * BYTES), w, BYTES);
        }
        noc_async_read_barrier();
        cb_push_back(CB_W, K_T);
        noc_semaphore_wait_min(inputs, layer + 1);
        cb_push_back(CB_X, K_T);
    }
    noc_semaphore_set(inputs, 0);
}

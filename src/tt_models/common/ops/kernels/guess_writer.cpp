// Guesser (ops/guess.py): ranks the logits of its experts. The first core merges the lists of all and sends the ids of
// the GUESS_K best to the prefetchers, which wait for them, and to the workers.
#include "api/dataflow/dataflow_api.h"
#include "router_rank.hpp"

constexpr uint32_t CB_LOGIT = get_compile_time_arg_val(0);
constexpr uint32_t CB_LISTS = get_compile_time_arg_val(1);
constexpr uint32_t COLS = get_compile_time_arg_val(2);
constexpr uint32_t ASKED = get_compile_time_arg_val(3);  // the first cores of the targets
constexpr uint32_t TARGETS = get_compile_time_arg_val(4);
constexpr uint32_t WORDS = (GUESS_K + 3) / 4;
constexpr uint32_t LIST_BYTES = 8 * GUESS_K;

// Runtime arguments from `arg` on: the semaphore that counts guesses, the addresses of their words, the targets.
void send(const uint32_t* id, uint32_t arg) {
    const uint32_t targets = arg + 1 + WORDS;
    for (uint32_t w = 0; w < WORDS; ++w) {
        uint32_t word = 0;
        for (uint32_t j = 4 * w; j < 4 * w + 4 && j < GUESS_K; ++j) {
            word |= id[j] << 8 * (j - 4 * w);
        }
        for (uint32_t i = 0; i < TARGETS; ++i) {
            const uint32_t at = get_arg_val<uint32_t>(targets + i);
            noc_inline_dw_write(get_noc_addr(at >> 16, at & 0xFFFF, get_arg_val<uint32_t>(arg + 1 + w)), word);
        }
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < ASKED; ++i) {
        const uint32_t at = get_arg_val<uint32_t>(targets + i);
        noc_semaphore_inc(get_noc_addr(at >> 16, at & 0xFFFF, get_arg_val<uint32_t>(arg)), 1);
    }
    noc_async_atomic_barrier();
}

void kernel_main() {
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t x = get_arg_val<uint32_t>(1), y = get_arg_val<uint32_t>(2);  // the first core
    const uint32_t lists = get_write_ptr(CB_LISTS);                             // the same address on every core
    const uint32_t mine = lists + col * LIST_BYTES;
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    for (uint32_t layer = 0; layer < LAYERS; ++layer) {
        cb_wait_front(CB_LOGIT, 1);
        rank_row<GUESS_K>(
            reinterpret_cast<const uint32_t*>(get_read_ptr(CB_LOGIT)),
            0,
            col * 32,
            32,
            reinterpret_cast<volatile uint32_t*>(mine));
        cb_pop_front(CB_LOGIT, 1);
        if (col != 0) {
            noc_async_write(mine, get_noc_addr(x, y, mine), LIST_BYTES);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(0)), 1);
            noc_async_atomic_barrier();
            continue;
        }
        noc_semaphore_wait(arrived, COLS - 1);
        noc_semaphore_set(arrived, 0);
        uint32_t id[GUESS_K], bits[GUESS_K];
        merge_lists<GUESS_K, COLS>(reinterpret_cast<const uint32_t*>(lists), id, bits);
        send(id, 3);
    }
}

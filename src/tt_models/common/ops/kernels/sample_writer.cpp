// Sampling head worker: keeps every user's KEEP largest logits of its columns in a heap, sorts them, and sends
// user b's list to the worker that merges it, worker b % STRIDE. That worker merges the lists of all workers
// into the user's TOP pairs, largest first. With KEEP < TOP, a pair is missed if its worker has KEEP better ones.
//
// The compute kernel adds the elementwise maximum of a block's column tiles (CB_MAX). Once the heaps are
// full, few of those beat the worst pair kept, and only then the columns behind it are looked at.
#include "api/dataflow/dataflow_api.h"
#include "linear_common.hpp"
#include "sample_lists.hpp"

constexpr uint32_t BATCH = get_compile_time_arg_val(NEXT_CT);
constexpr uint32_t TOP = get_compile_time_arg_val(NEXT_CT + 1);
constexpr uint32_t VOCAB = get_compile_time_arg_val(NEXT_CT + 2);  // later ids are padding
constexpr uint32_t KEEP = get_compile_time_arg_val(NEXT_CT + 3);
constexpr auto o_args = TensorAccessorArgs<NEXT_CT + 4>();
constexpr uint32_t CB_SLOTS = 2;
constexpr uint32_t CB_MAX = 3;
constexpr uint32_t SEM_DONE = 1;
constexpr uint32_t LIST = KEEP * sizeof(Pair), MERGED = TOP * sizeof(Pair);

// min-heap order: the worst pair at the root
FORCE_INLINE bool worse(int32_t k0, uint32_t t0, int32_t k1, uint32_t t1) { return before(k1, t1, k0, t0); }

FORCE_INLINE void sift(Pair* h, uint32_t n, uint32_t i, int32_t key, uint32_t token) {
    while (true) {
        uint32_t c = 2 * i + 1;
        if (c >= n) {
            break;
        }
        if (c + 1 < n && worse(h[c + 1].key, h[c + 1].token, h[c].key, h[c].token)) {
            ++c;
        }
        if (!worse(h[c].key, h[c].token, key, token)) {
            break;
        }
        h[i] = h[c];
        i = c;
    }
    h[i].key = key;
    h[i].token = token;
}

void kernel_main() {
    const uint32_t q = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t token_base = get_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_arg_val<uint32_t>(3);
    volatile tt_l1_ptr uint32_t* x_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X));
    cb_reserve_back(CB_X, K_T);
    noc_semaphore_wait(x_ready, 1);
    cb_push_back(CB_X, K_T);

    // [BATCH] heaps, then the lists that arrive from the workers (the same address everywhere)
    const uint32_t heaps = get_write_ptr(CB_SLOTS);
    const uint32_t inbox = heaps + BATCH * LIST;
    for (uint32_t b = 0; b < BATCH; ++b) {
        Pair* h = reinterpret_cast<Pair*>(heaps + b * LIST);
        for (uint32_t s = 0; s < KEEP; ++s) {
            h[s].key = LOWEST;
            h[s].token = 0xFFFFFFFFu;
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t at = (q + i * STRIDE) * COLS, first = token_base + at * 32;
        // the last block may reach beyond the vocabulary
        const uint32_t columns = N_T - at < COLS ? N_T - at : COLS;
        cb_wait_front(CB_OUT, COLS);
        cb_wait_front(CB_MAX, 1);
        volatile tt_l1_ptr uint32_t* tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_OUT));
        volatile tt_l1_ptr uint32_t* maxima = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_MAX));
        for (uint32_t b = 0; b < BATCH; ++b) {
            Pair* h = reinterpret_cast<Pair*>(heaps + b * LIST);
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t row = face_row(b, f, 4) / 4;
                for (uint32_t j = 0; j < 16; ++j) {
                    if (fkey(maxima[row + j]) < h[0].key) {  // nothing in this column of the block beats the worst kept
                        continue;
                    }
                    for (uint32_t c = 0; c < columns; ++c) {
                        const int32_t k = fkey(tiles[c * F32_TILE / 4 + row + j]);
                        const uint32_t token = first + c * 32 + f * 16 + j;
                        if (token < VOCAB && before(k, token, h[0].key, h[0].token)) {
                            sift(h, KEEP, 0, k, token);
                        }
                    }
                }
            }
        }
        cb_pop_front(CB_MAX, 1);
        cb_pop_front(CB_OUT, COLS);
    }
    // sort every heap, best first, and send it to its merger
    for (uint32_t b = 0; b < BATCH; ++b) {
        Pair* h = reinterpret_cast<Pair*>(heaps + b * LIST);
        for (uint32_t n = KEEP - 1; n > 0; --n) {
            const Pair last = h[n];
            h[n] = h[0];
            sift(h, n, 0, last.key, last.token);
        }
        const uint32_t m = b % STRIDE;
        const uint32_t x = get_arg_val<uint32_t>(4 + 2 * m), y = get_arg_val<uint32_t>(5 + 2 * m);
        noc_async_write(heaps + b * LIST, get_noc_addr(x, y, inbox + ((b / STRIDE) * STRIDE + q) * LIST), LIST);
    }
    noc_async_write_barrier();
    for (uint32_t m = 0; m < STRIDE && m < BATCH; ++m) {
        const uint32_t x = get_arg_val<uint32_t>(4 + 2 * m), y = get_arg_val<uint32_t>(5 + 2 * m);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(SEM_DONE)), 1);
    }
    noc_async_atomic_barrier();
    if (q >= BATCH) {
        return;
    }
    // merge the lists of my users
    const auto s_o = TensorAccessor(o_args, out_addr, BATCH * MERGED);
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_DONE));
    noc_semaphore_wait(done, STRIDE);
    const uint32_t merged = inbox + (BATCH + STRIDE - 1) / STRIDE * STRIDE * LIST;
    for (uint32_t j = 0; q + j * STRIDE < BATCH; ++j) {
        const uint32_t b = q + j * STRIDE;
        int32_t key[STRIDE];
        uint32_t token[STRIDE], at[STRIDE];
        for (uint32_t w = 0; w < STRIDE; ++w) {
            volatile tt_l1_ptr Pair* l = reinterpret_cast<volatile tt_l1_ptr Pair*>(inbox + (j * STRIDE + w) * LIST);
            key[w] = l->key;
            token[w] = l->token;
            at[w] = 0;
        }
        volatile tt_l1_ptr Pair* out = reinterpret_cast<volatile tt_l1_ptr Pair*>(merged + j * MERGED);
        for (uint32_t s = 0; s < TOP; ++s) {
            uint32_t best = 0;
            for (uint32_t w = 1; w < STRIDE; ++w) {
                if (before(key[w], token[w], key[best], token[best])) {
                    best = w;
                }
            }
            out[s].key = key[best];
            out[s].token = token[best];
            if (++at[best] < KEEP) {
                volatile tt_l1_ptr Pair* l =
                    reinterpret_cast<volatile tt_l1_ptr Pair*>(inbox + (j * STRIDE + best) * LIST) + at[best];
                key[best] = l->key;
                token[best] = l->token;
            } else {
                key[best] = LOWEST;
                token[best] = 0xFFFFFFFFu;
            }
        }
        noc_async_write(merged + j * MERGED, s_o.get_noc_addr(0) + b * MERGED, MERGED);
    }
    noc_async_write_barrier();
}

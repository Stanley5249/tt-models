// LM head worker: writes the fp32 logits row-major, one page per user, and tracks every user's largest logit; the
// result goes to the hub as (value bits, token id) pairs.
#include "api/dataflow/dataflow_api.h"
#include "linear_common.hpp"

constexpr uint32_t BATCH = get_compile_time_arg_val(NEXT_CT);
constexpr uint32_t HUB_X = get_compile_time_arg_val(NEXT_CT + 1);
constexpr uint32_t HUB_Y = get_compile_time_arg_val(NEXT_CT + 2);
constexpr auto out_args = TensorAccessorArgs<NEXT_CT + 3>();
constexpr uint32_t CB_BEST = 2;
constexpr uint32_t CB_ROWS = 3;
#ifdef NO_LOGITS
constexpr uint32_t CB_MAX = 5;  // the compute kernel's elementwise maximum of a block's column tiles
#endif
constexpr uint32_t SEM_DONE = 1;
constexpr uint32_t SLOT = 256;
constexpr uint32_t ROW_BYTES = COLS * 32 * 4;  // one user's logits of a block

// Columns of the block at `first` that belong to the vocabulary: the last block may reach beyond it, and a page of the
// logits has no room for more.
FORCE_INLINE uint32_t columns_of(uint32_t first) { return N_T - first < COLS ? N_T - first : COLS; }

// monotone signed key of a float
FORCE_INLINE int32_t fkey(uint32_t bits) { return (bits & 0x80000000u) ? int32_t(0x80000000u - bits) : int32_t(bits); }

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t q = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t token_base = get_arg_val<uint32_t>(3);
    const auto s_out = TensorAccessor(out_args, out_addr, N_T * 32 * 4);
    volatile tt_l1_ptr uint32_t* x_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X));
    cb_reserve_back(CB_X, K_T);
    noc_semaphore_wait(x_ready, 1);
    cb_push_back(CB_X, K_T);

    int32_t best[BATCH];
    uint32_t bits[BATCH], token[BATCH];
    for (uint32_t b = 0; b < BATCH; ++b) {
        best[b] = int32_t(0x80000000u);
        bits[b] = 0xFF800000u;
        token[b] = 0;
    }
#ifdef NO_LOGITS
    // only the best token: the maxima of a block's columns say where to look
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t first = (q + i * STRIDE) * COLS, columns = columns_of(first);
        cb_wait_front(CB_OUT, COLS);
        cb_wait_front(CB_MAX, 1);
        volatile tt_l1_ptr uint32_t* tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_OUT));
        volatile tt_l1_ptr uint32_t* maxima = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_MAX));
        for (uint32_t b = 0; b < BATCH; ++b) {
            int32_t m = best[b];
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t row = face_row(b, f, 4) / 4;
                for (uint32_t j = 0; j < 16; ++j) {
                    if (fkey(maxima[row + j]) < m) {
                        continue;
                    }
                    for (uint32_t c = 0; c < columns; ++c) {
                        const uint32_t v = tiles[c * F32_TILE / 4 + row + j];
                        const int32_t k = fkey(v);
                        const uint32_t t = token_base + first * 32 + c * 32 + f * 16 + j;
                        // ties go to the lowest token id, as a host argmax does
                        if (k > m || (k == m && t < token[b])) {
                            m = k;
                            bits[b] = v;
                            token[b] = t;
                        }
                    }
                }
            }
            best[b] = m;
        }
        cb_pop_front(CB_MAX, 1);
        cb_pop_front(CB_OUT, COLS);
    }
#else
    // two sets of row buffers, so a set is only refilled once its writes have left the core
    const uint32_t rows = get_write_ptr(CB_ROWS);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t first = (q + i * STRIDE) * COLS, columns = columns_of(first);
        cb_wait_front(CB_OUT, COLS);
        volatile tt_l1_ptr uint32_t* tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_OUT));
        const uint32_t set = rows + (i & 1) * BATCH * ROW_BYTES;
        if (i > 0) {
            noc_async_writes_flushed();
        }
        for (uint32_t b = 0; b < BATCH; ++b) {
            const uint32_t line_addr = set + b * ROW_BYTES;
            volatile tt_l1_ptr uint32_t* line = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(line_addr);
            int32_t m = best[b];
            uint32_t at = 0xFFFFFFFFu;
            uint32_t n = 0;
            for (uint32_t c = 0; c < columns; ++c) {
                for (uint32_t f = 0; f < 2; ++f) {
                    volatile tt_l1_ptr uint32_t* face = tiles + (c * F32_TILE + face_row(b, f, 4)) / 4;
                    for (uint32_t j = 0; j < 16; ++j, ++n) {
                        const uint32_t v = face[j];
                        line[n] = v;
                        const int32_t k = fkey(v);
                        if (k > m) {
                            m = k;
                            at = n;
                        }
                    }
                }
            }
            if (at != 0xFFFFFFFFu) {
                best[b] = m;
                bits[b] = line[at];
                token[b] = token_base + first * 32 + at;
            }
            noc_async_write(line_addr, s_out.get_noc_addr(b) + first * 32 * 4, columns * 32 * 4);
        }
        cb_pop_front(CB_OUT, COLS);
    }
#endif
    noc_async_write_barrier();
    const uint32_t mine = get_write_ptr(CB_BEST);
    volatile tt_l1_ptr uint32_t* send = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mine);
    for (uint32_t b = 0; b < BATCH; ++b) {
        send[2 * b] = bits[b];
        send[2 * b + 1] = token[b];
    }
    noc_async_write(mine, get_noc_addr(HUB_X, HUB_Y, mine + (1 + q) * SLOT), SLOT);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(HUB_X, HUB_Y, get_semaphore(SEM_DONE)), 1);
    noc_async_atomic_barrier();
}

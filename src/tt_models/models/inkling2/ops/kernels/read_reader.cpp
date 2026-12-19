// Reads a core's inputs, then gathers what the cores send in every round (see read.hpp).
// compile-time args: read.hpp's, then [STREAMS, STRIDE_Q, STRIDE_M, bytes of a tile of down and up] + accessors
// (sources, query, weight, down, up)
// common args: [query, its column, message query, its column, weight, down, up] of every stream, then the sources
// runtime args: [first width tile, jobs, (stream, tile row) of each job]
#include "api/dataflow/dataflow_api.h"
#include "ones.hpp"
#include "read.hpp"

constexpr uint32_t STREAMS = get_compile_time_arg_val(5);
constexpr uint32_t STRIDE_Q = get_compile_time_arg_val(6);
constexpr uint32_t STRIDE_M = get_compile_time_arg_val(7);
constexpr uint32_t GATE_TILE = get_compile_time_arg_val(8);
constexpr auto x_args = TensorAccessorArgs<9>();
constexpr auto q_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto w_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto d_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
constexpr auto u_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();

constexpr uint32_t PER_STREAM = 7;

using Words = volatile tt_l1_ptr uint32_t*;

// Reads `count` tiles from page `first` on, `stride` apart.
template <uint32_t BYTES, typename Accessor>
uint32_t read(const Accessor& from, uint32_t first, uint32_t stride, uint32_t count, uint32_t to) {
    for (uint32_t i = 0; i < count; ++i, to += BYTES) {
        noc_async_read(from.get_noc_addr(first + i * stride), to, BYTES);
    }
    return to;
}

uint32_t stream_of(uint32_t job) { return get_arg_val<uint32_t>(2 + 2 * job); }
bool starts_stream(uint32_t job) { return job == 0 || stream_of(job) != stream_of(job - 1); }

// Starts the reads of a job's sources, and of its queries if its stream is new. The weights wait for `read_weights`.
void read_sources(uint32_t job, uint32_t c0) {
    cb_reserve_back(CB_X, (SOURCES + BANK) * W);
    const uint32_t first = get_arg_val<uint32_t>(3 + 2 * job) * WIDTH + c0;
    uint32_t at = get_write_ptr(CB_X);
    for (uint32_t s = 0; s < SOURCES + BANK; ++s) {
        const uint32_t from = get_common_arg_val<uint32_t>(PER_STREAM * STREAMS + s);
        at = read<SHORT>(TensorAccessor(x_args, from, SHORT), first, 1, W, at);
    }
    if (!starts_stream(job)) {
        return;
    }
    const uint32_t s = stream_of(job) * PER_STREAM;
    cb_reserve_back(CB_Q, (BANK ? 2 : 1) * W);
    at = read<BF16>(
        TensorAccessor(q_args, get_common_arg_val<uint32_t>(s), BF16),
        c0 * STRIDE_Q + get_common_arg_val<uint32_t>(s + 1),
        STRIDE_Q,
        W,
        get_write_ptr(CB_Q));
    if (BANK) {
        const uint32_t column = get_common_arg_val<uint32_t>(s + 3);
        const auto from = TensorAccessor(q_args, get_common_arg_val<uint32_t>(s + 2), BF16);
        read<BF16>(from, c0 * STRIDE_M + column, STRIDE_M, W, at);
    }
}

void push_sources(uint32_t job) {
    noc_async_read_barrier();
    cb_push_back(CB_X, (SOURCES + BANK) * W);
    if (starts_stream(job)) {
        cb_push_back(CB_Q, (BANK ? 2 : 1) * W);
    }
}

// Starts the reads of a stream's weights, which `push_weights` hands over.
void read_weights(uint32_t job, uint32_t c0) {
    const uint32_t s = stream_of(job) * PER_STREAM;
    cb_reserve_back(CB_WEIGHT, W);
    // All rows of the stored tiles are the same.
    const auto weight = TensorAccessor(w_args, get_common_arg_val<uint32_t>(s + 4), BF16);
    uint32_t at = get_write_ptr(CB_WEIGHT);
    for (uint32_t w = 0; w < W; ++w, at += SHORT) {
        const uint64_t from = weight.get_noc_addr(c0 + w);
        if constexpr (SHORT == BF16) {
            noc_async_read(from, at, BF16);
        } else {
            noc_async_read(from, at, SHORT / 2);
            noc_async_read(from + BF16 / 4, at + SHORT / 2, SHORT / 2);
        }
    }
    if (BANK) {
        const auto down = TensorAccessor(d_args, get_common_arg_val<uint32_t>(s + 5), GATE_TILE);
        const auto up = TensorAccessor(u_args, get_common_arg_val<uint32_t>(s + 6), GATE_TILE);
        cb_reserve_back(CB_DOWN, 2 * W * INNER);
        cb_reserve_back(CB_UP, 2 * W * INNER);
        at = read<GATE_TILE>(down, c0 * INNER, 1, W * INNER, get_write_ptr(CB_DOWN));
        read<GATE_TILE>(down, (WIDTH + c0) * INNER, 1, W * INNER, at);
        at = get_write_ptr(CB_UP);
        for (uint32_t i = 0; i < INNER; ++i) {
            at = read<GATE_TILE>(up, i * 2 * WIDTH + c0, 1, W, at);
            at = read<GATE_TILE>(up, (i * 2 + 1) * WIDTH + c0, 1, W, at);
        }
    }
}

void push_weights() {
    noc_async_read_barrier();
    cb_push_back(CB_WEIGHT, W);
    if (BANK) {
        cb_push_back(CB_DOWN, 2 * W * INNER);
        cb_push_back(CB_UP, 2 * W * INNER);
    }
}

// Copies ROWS numbers into a column. A load takes 8 cycles, but the next loads need not wait for it.
FORCE_INLINE void copy_column(const tt_l1_ptr uint32_t* from, tt_l1_ptr uint32_t* to) {
    constexpr uint32_t whole = ROWS / 8 * 8;
    for (uint32_t row = 0; row < whole; row += 8, from += 8) {
        const uint32_t a = from[0], b = from[1], c = from[2], d = from[3];
        const uint32_t e = from[4], f = from[5], g = from[6], h = from[7];
        tt_l1_ptr uint32_t* at = to + word_of(row);
        at[0] = a;
        at[16] = b;
        at[32] = c;
        at[48] = d;
        at[64] = e;
        at[80] = f;
        at[96] = g;
        at[112] = h;
    }
    for (uint32_t row = whole; row < ROWS; ++row) {
        to[word_of(row)] = *from++;
    }
}

void gather(uint32_t round) {
    const uint32_t count = scalars_of(round);
    cb_reserve_back(CB_ALL, SCALARS);
    const uint32_t all = get_write_ptr(CB_ALL);
    Words arrived = reinterpret_cast<Words>(get_semaphore(FIRST_SEMAPHORE + round));
    noc_semaphore_wait_min(arrived, CORES);
    noc_semaphore_set(arrived, 0);
    invalidate_l1_cache();
    const uint32_t stage = get_write_ptr(CB_STAGE) + round * CORES * BLOCK;
    for (uint32_t core = 0; core < CORES; ++core) {
        const tt_l1_ptr uint32_t* from = reinterpret_cast<const tt_l1_ptr uint32_t*>(stage + core * BLOCK);
        for (uint32_t k = 0; k < count; ++k) {
            copy_column(from + k * ROWS, reinterpret_cast<tt_l1_ptr uint32_t*>(all + k * F32) + core);
        }
    }
    cb_push_back(CB_ALL, SCALARS);
    if (round == 1) {
        cb_push_back(CB_INNERS, CORES * 2 * INNER);
    }
}

void kernel_main() {
    const uint32_t c0 = get_arg_val<uint32_t>(0), jobs = get_arg_val<uint32_t>(1);
    read_sources(0, c0);
    push_ones(CB_ONES);
    // The columns beyond the cores' stay zero.
    const uint32_t all = get_write_ptr(CB_ALL);
    for (uint32_t done = 0; done < SCALARS * F32; done += MEM_ZEROS_SIZE) {
        const uint32_t left = SCALARS * F32 - done;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), all + done, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    for (uint32_t job = 0; job < jobs; ++job) {
        push_sources(job);
        // What comes next arrives while the first round computes.
        if (starts_stream(job)) {
            read_weights(job, c0);
        }
        if (job + 1 < jobs) {
            read_sources(job + 1, c0);
        }
        gather(0);
        if (starts_stream(job)) {
            push_weights();
        }
        if (BANK) {
            gather(1);
        }
        gather(2);
    }
}

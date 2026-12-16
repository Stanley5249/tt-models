// Reads a core's inputs, then gathers what the cores send in every round (see read.hpp).
// compile-time args: read.hpp's, then [STRIDE_Q, STRIDE_M, bytes of a tile of down and up] + accessors (sources, query,
// weight, down, up)
// runtime args: [first width tile, query, its column, message query, its column, weight, down, up, sources...]
#include "api/dataflow/dataflow_api.h"
#include "ones.hpp"
#include "read.hpp"

constexpr uint32_t STRIDE_Q = get_compile_time_arg_val(5);
constexpr uint32_t STRIDE_M = get_compile_time_arg_val(6);
constexpr uint32_t GATE_TILE = get_compile_time_arg_val(7);
constexpr auto x_args = TensorAccessorArgs<8>();
constexpr auto q_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto w_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto d_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
constexpr auto u_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();

using Words = volatile tt_l1_ptr uint32_t*;

void zero(uint32_t address, uint32_t bytes) {
    for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
        const uint32_t size = bytes - done < MEM_ZEROS_SIZE ? bytes - done : MEM_ZEROS_SIZE;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), address + done, size);
    }
}

// Reads `count` tiles from page `first` on, `stride` apart.
template <uint32_t BYTES, typename Accessor>
uint32_t read(const Accessor& from, uint32_t first, uint32_t stride, uint32_t count, uint32_t to) {
    for (uint32_t i = 0; i < count; ++i, to += BYTES) {
        noc_async_read(from.get_noc_addr(first + i * stride), to, BYTES);
    }
    return to;
}

void kernel_main() {
    const uint32_t c0 = get_arg_val<uint32_t>(0);
    cb_reserve_back(CB_X, (SOURCES + BANK) * W);
    cb_reserve_back(CB_Q, (BANK ? 2 : 1) * W);
    uint32_t at = get_write_ptr(CB_X);
    for (uint32_t s = 0; s < SOURCES + BANK; ++s) {
        at = read<SHORT>(TensorAccessor(x_args, get_arg_val<uint32_t>(8 + s), SHORT), c0, 1, W, at);
    }
    at = read<BF16>(
        TensorAccessor(q_args, get_arg_val<uint32_t>(1), BF16),
        c0 * STRIDE_Q + get_arg_val<uint32_t>(2),
        STRIDE_Q,
        W,
        get_write_ptr(CB_Q));
    if (BANK) {
        const uint32_t column = get_arg_val<uint32_t>(4);
        read<BF16>(TensorAccessor(q_args, get_arg_val<uint32_t>(3), BF16), c0 * STRIDE_M + column, STRIDE_M, W, at);
    }
    push_ones(CB_ONES);
    cb_push_back(CB_X, (SOURCES + BANK) * W);
    cb_push_back(CB_Q, (BANK ? 2 : 1) * W);

    // The other inputs arrive while the first round computes.
    cb_reserve_back(CB_WEIGHT, W);
    // All rows of the stored tiles are the same.
    const auto weight = TensorAccessor(w_args, get_arg_val<uint32_t>(5), BF16);
    for (uint32_t w = 0; w < W; ++w) {
        const uint64_t from = weight.get_noc_addr(c0 + w);
        noc_async_read(from, get_write_ptr(CB_WEIGHT) + w * SHORT, SHORT / 2);
        noc_async_read(from + BF16 / 4, get_write_ptr(CB_WEIGHT) + w * SHORT + SHORT / 2, SHORT / 2);
    }
    if (BANK) {
        const auto down = TensorAccessor(d_args, get_arg_val<uint32_t>(6), GATE_TILE);
        const auto up = TensorAccessor(u_args, get_arg_val<uint32_t>(7), GATE_TILE);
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
    noc_async_read_barrier();
    cb_push_back(CB_WEIGHT, W);
    if (BANK) {
        cb_push_back(CB_DOWN, 2 * W * INNER);
        cb_push_back(CB_UP, 2 * W * INNER);
    }

    const uint32_t stage = get_write_ptr(CB_STAGE);
    for (uint32_t round = 0; round < ROUNDS; ++round) {
        if (!has(round)) {
            continue;
        }
        const uint32_t count = scalars_of(round);
        cb_reserve_back(CB_ALL, count);
        const uint32_t all = get_write_ptr(CB_ALL);
        zero(all, count * F32);
        noc_async_read_barrier();
        Words arrived = reinterpret_cast<Words>(get_semaphore(round));
        noc_semaphore_wait_min(arrived, CORES);
        noc_semaphore_set(arrived, 0);
        for (uint32_t core = 0; core < CORES; ++core) {
            Words from = reinterpret_cast<Words>(stage + (round * CORES + core) * BLOCK);
            for (uint32_t k = 0; k < count; ++k) {
                Words tile = reinterpret_cast<Words>(all + k * F32);
                for (uint32_t row = 0; row < ROWS; ++row) {
                    tile[row * 16 + core] = from[k * ROWS + row];
                }
            }
        }
        cb_push_back(CB_ALL, count);
        if (round == 1) {
            cb_push_back(CB_INNERS, CORES * 2 * INNER);
        }
    }
}

// Sends a core's part of every round to all cores of the stream, and writes the result (see read.hpp).
// compile-time args: read.hpp's, then accessor (out)
// runtime args: [out, own number, x and y of every core]
#include "api/dataflow/dataflow_api.h"
#include "read.hpp"

constexpr auto o_args = TensorAccessorArgs<5>();

using Words = volatile tt_l1_ptr uint32_t*;

void kernel_main() {
    const auto out = TensorAccessor(o_args, get_arg_val<uint32_t>(0), BF16);
    const uint32_t me = get_arg_val<uint32_t>(1);
    const uint32_t stage = get_write_ptr(CB_STAGE);
    const uint32_t inners = get_write_ptr(CB_INNERS);
    const uint32_t send = get_write_ptr(CB_SEND);
    const auto core = [](uint32_t i, uint32_t address) {
        return get_noc_addr(get_arg_val<uint32_t>(2 + 2 * i), get_arg_val<uint32_t>(3 + 2 * i), address);
    };
    for (uint32_t round = 0; round < ROUNDS; ++round) {
        if (!has(round)) {
            continue;
        }
        const uint32_t count = scalars_of(round);
        cb_wait_front(CB_PART, count);
        const uint32_t part = get_read_ptr(CB_PART);
        for (uint32_t k = 0; k < count; ++k) {
            for (uint32_t row = 0; row < ROWS; ++row) {
                reinterpret_cast<Words>(send)[k * ROWS + row] = reinterpret_cast<Words>(part + k * F32)[row * 16];
            }
        }
        cb_pop_front(CB_PART, count);
        if (round == 1) {
            cb_wait_front(CB_INNER, 2 * INNER);
        }
        for (uint32_t i = 0; i < CORES; ++i) {
            noc_async_write(send, core(i, stage + (round * CORES + me) * BLOCK), count * ROWS * 4);
            if (round == 1) {
                // The live rows are in the upper half of a tile.
                for (uint32_t t = 0; t < 2 * INNER; ++t) {
                    noc_async_write(
                        get_read_ptr(CB_INNER) + t * F32, core(i, inners + (me * 2 * INNER + t) * F32), F32 / 2);
                }
            }
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < CORES; ++i) {
            noc_semaphore_inc(core(i, get_semaphore(round)), 1);
        }
        noc_async_atomic_barrier();
        if (round == 1) {
            cb_pop_front(CB_INNER, 2 * INNER);
        }
    }
    cb_wait_front(CB_OUT, W);
    for (uint32_t w = 0; w < W; ++w) {
        noc_async_write(get_read_ptr(CB_OUT) + w * BF16, out.get_noc_addr(me * W + w), BF16);
    }
    noc_async_write_barrier();
    cb_pop_front(CB_OUT, W);
}

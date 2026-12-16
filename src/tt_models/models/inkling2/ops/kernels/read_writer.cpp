// Sends a core's part of every round to all cores of the stream, and writes the result (see read.hpp).
// compile-time args: read.hpp's, then [STREAMS] + accessor (out)
// common args: [out of every stream], with SIGNAL then x and y of the SIGNALED cores that wait for the outputs: every
// core increments their semaphore SIGNAL once per job. runtime args: [own number, jobs, x and y of every core, (stream, tile row) of each job]
#include "api/dataflow/dataflow_api.h"
#include "read.hpp"

constexpr uint32_t STREAMS = get_compile_time_arg_val(5);
constexpr auto o_args = TensorAccessorArgs<6>();

using Words = volatile tt_l1_ptr uint32_t*;

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0), jobs = get_arg_val<uint32_t>(1);
    const uint32_t stage = get_write_ptr(CB_STAGE);
    const uint32_t inners = get_write_ptr(CB_INNERS);
    const uint32_t send = get_write_ptr(CB_SEND);
    const auto core = [](uint32_t i, uint32_t address) {
        return get_noc_addr(get_arg_val<uint32_t>(2 + 2 * i), get_arg_val<uint32_t>(3 + 2 * i), address);
    };
    for (uint32_t job = 0; job < jobs; ++job) {
    for (uint32_t round = 0; round < ROUNDS; ++round) {
        if (!has(round)) {
            continue;
        }
        const uint32_t count = scalars_of(round);
        cb_wait_front(CB_PART, SCALARS);
        const uint32_t part = get_read_ptr(CB_PART);
        for (uint32_t k = 0; k < count; ++k) {
            for (uint32_t row = 0; row < ROWS; ++row) {
                reinterpret_cast<Words>(send)[k * ROWS + row] = reinterpret_cast<Words>(part + k * F32)[word_of(row)];
            }
        }
        cb_pop_front(CB_PART, SCALARS);
        if (round == 1) {
            cb_wait_front(CB_INNER, 2 * INNER);
        }
        for (uint32_t i = 0; i < CORES; ++i) {
            noc_async_write(send, core(i, stage + (round * CORES + me) * BLOCK), count * ROWS * 4);
            if (round == 1) {
                noc_async_write(get_read_ptr(CB_INNER), core(i, inners + me * 2 * INNER * F32), 2 * INNER * F32);
            }
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < CORES; ++i) {
            noc_semaphore_inc(core(i, get_semaphore(FIRST_SEMAPHORE + round)), 1);
        }
        noc_async_atomic_barrier();
        if (round == 1) {
            cb_pop_front(CB_INNER, 2 * INNER);
        }
    }
    const uint32_t stream = get_arg_val<uint32_t>(2 + 2 * CORES + 2 * job);
    const uint32_t tile = get_arg_val<uint32_t>(3 + 2 * CORES + 2 * job) * WIDTH + me * W;
    const auto out = TensorAccessor(o_args, get_common_arg_val<uint32_t>(stream), SHORT);
    cb_wait_front(CB_OUT, W);
    for (uint32_t w = 0; w < W; ++w) {
        noc_async_write(get_read_ptr(CB_OUT) + w * SHORT, out.get_noc_addr(tile + w), SHORT);
    }
    noc_async_write_barrier();
    cb_pop_front(CB_OUT, W);
#ifdef SIGNAL
    for (uint32_t i = 0; i < SIGNALED; ++i) {
        const uint32_t x = get_common_arg_val<uint32_t>(STREAMS + 2 * i);
        const uint32_t y = get_common_arg_val<uint32_t>(STREAMS + 2 * i + 1);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(SIGNAL)), 1);
    }
    noc_async_atomic_barrier();
#endif
    }
}

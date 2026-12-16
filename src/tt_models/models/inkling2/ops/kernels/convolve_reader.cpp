// One step of a causal convolution: reads the new input, the last LAGS ones and the taps of some width tiles, then
// moves the rows of the live sequences one lag back in the state.
// compile-time args: [WIDTH, PARTS] + accessors (x, state, taps, parts)
// runtime args: [x, state, taps, parts, first width tile, count]
#include "api/dataflow/dataflow_api.h"
#include "rows.hpp"

constexpr uint32_t CB_X = 0, CB_TAPS = 1, CB_PARTS = 2;
constexpr uint32_t WIDTH = get_compile_time_arg_val(0);
constexpr uint32_t PARTS = get_compile_time_arg_val(1);
constexpr auto x_args = TensorAccessorArgs<2>();
constexpr auto s_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto p_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr uint32_t LAGS = 3;
constexpr uint32_t BF16 = 2048;

void kernel_main() {
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), BF16);
    const auto state = TensorAccessor(s_args, get_arg_val<uint32_t>(1), BF16);
    const auto taps = TensorAccessor(t_args, get_arg_val<uint32_t>(2), BF16);
    const auto s_parts = TensorAccessor(p_args, get_arg_val<uint32_t>(3), PARTS * sizeof(Part));
    const uint32_t first = get_arg_val<uint32_t>(4), count = get_arg_val<uint32_t>(5);
    const uint32_t tiles = count * (LAGS + 1);
    cb_reserve_back(CB_X, tiles);
    cb_reserve_back(CB_TAPS, tiles);
    const uint32_t inputs = get_write_ptr(CB_X), parts_at = get_write_ptr(CB_PARTS);
    uint32_t to_x = inputs, to_taps = get_write_ptr(CB_TAPS);
    for (uint32_t c = first; c < first + count; ++c) {
        noc_async_read(x.get_noc_addr(c), to_x, BF16);
        for (uint32_t lag = 0; lag < LAGS; ++lag) {
            noc_async_read(state.get_noc_addr(lag * WIDTH + c), to_x + (lag + 1) * BF16, BF16);
        }
        to_x += (LAGS + 1) * BF16;
        for (uint32_t lag = 0; lag <= LAGS; ++lag, to_taps += BF16) {
            noc_async_read(taps.get_noc_addr(lag * WIDTH + c), to_taps, BF16);
        }
    }
    noc_async_read(s_parts.get_noc_addr(0), parts_at, PARTS * sizeof(Part));
    noc_async_read_barrier();
    cb_push_back(CB_X, tiles);
    cb_push_back(CB_TAPS, tiles);

    volatile tt_l1_ptr Part* parts = reinterpret_cast<volatile tt_l1_ptr Part*>(parts_at);
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t lag = 0; lag < LAGS; ++lag) {
            const uint32_t from = inputs + (i * (LAGS + 1) + lag) * BF16;
            const uint64_t to = state.get_noc_addr(lag * WIDTH + first + i);
            for (uint32_t slot = 0; slot < PARTS; ++slot) {
                if (parts[slot].count != 0) {
                    noc_async_write(from + row16(slot), to + row16(slot), 32);
                    noc_async_write(from + row16(slot) + FACE16, to + row16(slot) + FACE16, 32);
                }
            }
        }
    }
    noc_async_write_barrier();
}

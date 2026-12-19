// Reads the convolution windows of a head's keys or values (see heads.hpp).
// compile-time args: heads.hpp's, then [WIDTH, PARTS, LANES] + accessors (x, state, taps, parts)
// runtime args: [x, state, taps, parts, first page of x, first column of the state, page of the change, its column]
#include "heads.hpp"
#include "ones.hpp"
#include "window.hpp"

constexpr uint32_t WIDTH = get_compile_time_arg_val(3);
constexpr uint32_t PARTS = get_compile_time_arg_val(4);
constexpr uint32_t LANES = get_compile_time_arg_val(5);
constexpr auto x_args = TensorAccessorArgs<6>();
constexpr auto s_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto p_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();

void kernel_main() {
    const auto s_x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), SHORT);
    const auto s_state = TensorAccessor(s_args, get_arg_val<uint32_t>(1), 2048);
    const auto s_taps = TensorAccessor(t_args, get_arg_val<uint32_t>(2), 2048);
    const auto s_parts = TensorAccessor(p_args, get_arg_val<uint32_t>(3));
    const uint32_t page = get_arg_val<uint32_t>(4), column = get_arg_val<uint32_t>(5);
    const uint32_t parts_at = get_write_ptr(CB_PARTS), kept = get_write_ptr(CB_RAW);
    const uint32_t raw_change = kept + DT * 2 * PARTS * LAGS * 64;
    cb_reserve_back(CB_X, DT * TAPS);
    cb_reserve_back(CB_TAPS, DT * TAPS);
    const uint32_t x = get_write_ptr(CB_X), taps = get_write_ptr(CB_TAPS);
    for (uint32_t i = 0; i < DT; ++i) {
        request_taps<ROWS, WIDTH>(s_taps, column + i, taps + i * TAPS * SHORT);
    }
    if (FLAG) {
        noc_async_read(s_x.get_noc_addr(get_arg_val<uint32_t>(6)), raw_change, SHORT / 2);
    }
    noc_async_read(s_parts.get_noc_addr(0), parts_at, PARTS * sizeof(Part));
    noc_async_read_barrier();
    cb_push_back(CB_TAPS, DT * TAPS);
    const Window<ROWS, PARTS, LANES, WIDTH, decltype(s_state)> window(s_state, parts_at);
    for (uint32_t i = 0; i < DT; ++i) {
        window.request(s_x, page + i, column + i, x + i * TAPS * SHORT, kept + i * window.SCRATCH);
    }
    if (FLAG) {
        cb_reserve_back(CB_CHANGE, TAPS);
        const uint32_t first = get_arg_val<uint32_t>(7);
        for (uint32_t lag = 0; lag < TAPS; ++lag) {
            for (uint32_t row = 0; row < ROWS; ++row) {
                const uint32_t from = raw_change + row * 32 + (first + lag) * 2;
                const uint32_t to = get_write_ptr(CB_CHANGE) + lag * SHORT + row * 32;
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(to) =
                    *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(from);
            }
        }
        cb_push_back(CB_CHANGE, TAPS);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < DT; ++i) {
        window.finish(column + i, x + i * TAPS * SHORT, kept + i * window.SCRATCH);
    }
    cb_push_back(CB_X, DT * TAPS);
    push_ones(CB_ONES);
    noc_async_write_barrier();
}

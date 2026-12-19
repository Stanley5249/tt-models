// Reads the convolution windows of some width tiles and the residual stream (see window.hpp).
// compile-time args: [WIDTH, PARTS, LANES, ROWS, EACH, RESIDUAL] + accessors (x, state, taps, parts, residual)
// runtime args: [x, state, taps, parts, residual, first width tile]
#include "window.hpp"

constexpr uint32_t WIDTH = get_compile_time_arg_val(0);
constexpr uint32_t PARTS = get_compile_time_arg_val(1);
constexpr uint32_t LANES = get_compile_time_arg_val(2);
constexpr uint32_t ROWS = get_compile_time_arg_val(3);
constexpr uint32_t EACH = get_compile_time_arg_val(4);
constexpr uint32_t RESIDUAL = get_compile_time_arg_val(5);
constexpr auto x_args = TensorAccessorArgs<6>();
constexpr auto s_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto p_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr auto r_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
constexpr uint32_t SHORT = ROWS * 64;

void kernel_main() {
    const auto s_x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), SHORT);
    const auto s_state = TensorAccessor(s_args, get_arg_val<uint32_t>(1), 2048);
    const auto s_taps = TensorAccessor(t_args, get_arg_val<uint32_t>(2), 2048);
    const auto s_parts = TensorAccessor(p_args, get_arg_val<uint32_t>(3));
    const auto s_residual = TensorAccessor(r_args, get_arg_val<uint32_t>(4), SHORT);
    const uint32_t first = get_arg_val<uint32_t>(5);
    const uint32_t parts_at = get_write_ptr(CB_PARTS), kept = get_write_ptr(CB_RAW);
    cb_reserve_back(CB_X, EACH * TAPS);
    cb_reserve_back(CB_TAPS, EACH * TAPS);
    cb_reserve_back(CB_RESIDUAL, EACH);
    const uint32_t x = get_write_ptr(CB_X), taps = get_write_ptr(CB_TAPS);
    for (uint32_t i = 0; i < EACH; ++i) {
        if (RESIDUAL) {
            noc_async_read(s_residual.get_noc_addr(first + i), get_write_ptr(CB_RESIDUAL) + i * SHORT, SHORT);
        }
        request_taps<ROWS, WIDTH>(s_taps, first + i, taps + i * TAPS * SHORT);
    }
    noc_async_read(s_parts.get_noc_addr(0), parts_at, PARTS * sizeof(Part));
    noc_async_read_barrier();
    cb_push_back(CB_RESIDUAL, EACH);
    cb_push_back(CB_TAPS, EACH * TAPS);
    const Window<ROWS, PARTS, LANES, WIDTH, decltype(s_state)> window(s_state, parts_at);
    for (uint32_t i = 0; i < EACH; ++i) {
        window.request(s_x, first + i, first + i, x + i * TAPS * SHORT, kept + i * window.SCRATCH);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < EACH; ++i) {
        window.finish(first + i, x + i * TAPS * SHORT, kept + i * window.SCRATCH);
    }
    cb_push_back(CB_X, EACH * TAPS);
    noc_async_write_barrier();
}

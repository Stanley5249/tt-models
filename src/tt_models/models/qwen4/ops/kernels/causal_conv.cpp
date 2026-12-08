// Causal conv of prefill, data movement. A unit is one channel tile column c and the row tiles
// [r0, r1) of it. The reader (READER defined) loads the shift matrices once, then per unit the four
// tap tiles of c, the tile before the unit (the tile above, or the cache's history when r0 is 0), and
// the unit's input tiles; the writer stores the output tiles.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_X = 0;
constexpr uint32_t CB_TAP = 1;
constexpr uint32_t CB_SHIFT = 2;
constexpr uint32_t CB_OUT = 16;
constexpr uint32_t TAPS = 4;
constexpr uint32_t SHIFTS = 10;
constexpr uint32_t X_COLS = get_compile_time_arg_val(0);  // tiles per row of the input
constexpr uint32_t C_T = get_compile_time_arg_val(1);     // channel tiles
// compile-time argument 2: the row tiles, which only key the program cache

#ifdef READER
constexpr auto x_args = TensorAccessorArgs<3>();
constexpr auto h_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
constexpr auto s_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();

FORCE_INLINE void push(uint32_t cb, uint64_t src, uint32_t bytes) {
    cb_reserve_back(cb, 1);
    noc_async_read(src, get_write_ptr(cb), bytes);
    noc_async_read_barrier();
    cb_push_back(cb, 1);
}

void kernel_main() {
    const uint32_t xb = get_tile_size(CB_X), tb = get_tile_size(CB_TAP), sb = get_tile_size(CB_SHIFT);
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), xb);
    const auto h = TensorAccessor(h_args, get_arg_val<uint32_t>(1), xb);
    const auto t = TensorAccessor(t_args, get_arg_val<uint32_t>(2), tb);
    const auto s = TensorAccessor(s_args, get_arg_val<uint32_t>(3), sb);
    const uint32_t units = get_arg_val<uint32_t>(4);
    cb_reserve_back(CB_SHIFT, SHIFTS);
    for (uint32_t i = 0; i < SHIFTS; ++i) {
        noc_async_read(s.get_noc_addr(i), get_write_ptr(CB_SHIFT) + i * sb, sb);
    }
    noc_async_read_barrier();
    cb_push_back(CB_SHIFT, SHIFTS);
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t c = get_arg_val<uint32_t>(5 + 3 * u);
        const uint32_t r0 = get_arg_val<uint32_t>(6 + 3 * u);
        const uint32_t r1 = get_arg_val<uint32_t>(7 + 3 * u);
        cb_reserve_back(CB_TAP, TAPS);
        for (uint32_t j = 0; j < TAPS; ++j) {
            noc_async_read(t.get_noc_addr(j * C_T + c), get_write_ptr(CB_TAP) + j * tb, tb);
        }
        noc_async_read_barrier();
        cb_push_back(CB_TAP, TAPS);
        push(CB_X, r0 == 0 ? h.get_noc_addr(c) : x.get_noc_addr((r0 - 1) * X_COLS + c), xb);
        for (uint32_t r = r0; r < r1; ++r) {
            push(CB_X, x.get_noc_addr(r * X_COLS + c), xb);
        }
    }
}
#else
constexpr auto o_args = TensorAccessorArgs<3>();

void kernel_main() {
    const uint32_t ob = get_tile_size(CB_OUT);
    const auto o = TensorAccessor(o_args, get_arg_val<uint32_t>(0), ob);
    const uint32_t units = get_arg_val<uint32_t>(4);
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t c = get_arg_val<uint32_t>(5 + 3 * u);
        const uint32_t r0 = get_arg_val<uint32_t>(6 + 3 * u);
        const uint32_t r1 = get_arg_val<uint32_t>(7 + 3 * u);
        for (uint32_t r = r0; r < r1; ++r) {
            cb_wait_front(CB_OUT, 1);
            noc_async_write(get_read_ptr(CB_OUT), o.get_noc_addr(r * C_T + c), ob);
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, 1);
        }
    }
    noc_async_write_barrier();
}
#endif
